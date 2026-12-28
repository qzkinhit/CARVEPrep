"""Replay adoption from recorded reference scores without changing the measured sweep."""
from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pytest

from carveprep.api.carveprep import CARVEPrep
from carveprep.config import CARVEPrepConfig
from carveprep.core.adoption.adopt import adopt_policy
from carveprep.tests.conftest import make_fd_table
from carveprep.utils.contracts import DatasetBlob


def test_two_stage_trace_preserves_scores_calls_and_replays_subsets(monkeypatch):
    frame = make_fd_table(n_groups=12, per_group=4)
    reference = make_fd_table(n_groups=8, per_group=4, seed=2)
    features = ["key", "b_code", "c_code", "reading"]
    blob = DatasetBlob(name="trace", dirty=frame, clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=features)
    weights = np.ones(len(frame))
    weights[::4] = 0
    one_class = frame.assign(label="pos")
    # Use the same DataFrame for two candidate names.
    candidates = {"nofix": (frame, None), "influence@0.3": (frame, weights),
                  "rho_loss@0.3": (frame, np.ones(len(frame))),
                  "influence_repair@0.3": (one_class, weights),
                  "rho_loss_repair@0.3": (frame, weights.copy()),
                  "carveprep@0.3": (frame.copy(), weights.copy())}
    cfg = CARVEPrepConfig(device="cpu", seed=4, adoption_topk=2, probe_seeds=3,
                          adoption_racing=False, bootstrap_n=30)
    calls = []
    loop = ModuleType("carveprep.training.finetune_loop")

    def fit(training, config, reference, lora, seed, init_state=None):
        assert reference is None
        assert config.early_stop_patience == 0
        calls.append((len(training.X), seed))
        return len(training.X), seed

    def rows(outcome, support, labels, query, truth):
        size, seed = outcome
        return (np.random.default_rng(seed).random(len(truth)) < size / 64).astype(float)

    loop.finetune_tabpfn = fit
    loop.icl_rowscores = rows
    monkeypatch.setitem(sys.modules, "carveprep.training.finetune_loop", loop)
    plain = CARVEPrep(cfg=cfg)._two_stage_adopt(candidates, reference, blob, cfg)
    plain_calls = calls.copy()
    calls.clear()
    trace = {}
    traced_cfg = cfg.with_updates(extra={"adoption_trace": trace})
    traced = CARVEPrep(cfg=traced_cfg)._two_stage_adopt(candidates, reference, blob, traced_cfg)
    assert calls == plain_calls
    assert plain[0] == traced[0] == trace["chosen"]
    assert {k: v for k, v in plain[1].items() if k != "finetune_seconds"} == {
        k: v for k, v in traced[1].items() if k != "finetune_seconds"}
    assert trace["candidate_order"] == list(candidates)
    assert trace["reference_index"] == reference.index.tolist()
    assert trace["screen_probe"] == "proxy"
    stage = trace["finetune"]
    assert stage["candidate_order"] == trace["finalists"]
    for name, detail in stage["details"].items():
        if name == "influence_repair@0.3":
            assert detail["reason"] == "single_surviving_class"
            assert stage["row_scores"][name] is None
        else:
            assert detail["seeds"] == [4, 105, 206]
            np.testing.assert_array_equal(np.mean(detail["runs"], axis=0), stage["row_scores"][name])
    for allowed in ({"nofix", "influence@0.3", "rho_loss@0.3"},
                    {"nofix", "influence@0.3", "rho_loss@0.3", "influence_repair@0.3",
                     "rho_loss_repair@0.3"}, set(trace["finalists"])):
        subset = {name: candidates[name] for name in trace["finalists"] if name in allowed}
        order = iter(["nofix"] + [name for name in subset if name != "nofix"])

        def recorded_rows(*args):
            return stage["row_scores"][next(order)]

        replay, scores = adopt_policy(subset, reference, blob, cfg, scorer=recorded_rows)
        assert all(scores[name] == stage["scores"][name] for name in scores)
        if allowed == set(trace["finalists"]):
            assert replay == trace["chosen"]
    assert calls == plain_calls
    frame.iloc[0, 0] = "changed after adoption"
    weights[0] = 1
    assert trace["candidates"]["nofix"][0].iloc[0, 0] != frame.iloc[0, 0]
    assert trace["candidates"]["influence@0.3"][1][0] == 0


@pytest.mark.parametrize("missing_anchor", [False, True])
def test_reference_trace_keeps_unscorable_and_unvisited_candidates_distinct(missing_anchor):
    frame = make_fd_table(n_groups=4, per_group=3)
    blob = DatasetBlob(name="trace", dirty=frame, clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=["key", "b_code", "c_code", "reading"])
    candidates = {"nofix": (frame, None), "unscorable": (frame.copy(), None)}
    values = iter([None if missing_anchor else np.ones(len(frame)), None])
    trace = {}
    chosen, scores = adopt_policy(candidates, frame, blob, CARVEPrepConfig(bootstrap_n=10),
                                  scorer=lambda *args: next(values), trace=trace)
    assert chosen == trace["chosen"] == "nofix"
    assert scores == trace["scores"]
    assert trace["scored_order"] == (["nofix"] if missing_anchor else list(candidates))
    assert ("unscorable" in trace["row_scores"]) is not missing_anchor


@pytest.mark.parametrize("before,after", [(["old"], ["a", "b", "c"]), (["a", "c"], ["a", "b"])])
def test_icl_probability_labels_use_the_current_fit(before, after):
    from carveprep.core.adoption.icl_probe import _scores_with_tiebreak
    class LazyAdapter:
        classes_ = np.asarray(before)
        calls = 0
        def predict_proba(self, query):
            self.calls += 1
            self.classes_ = np.asarray(after)
            return np.eye(len(after))
    model = LazyAdapter()
    result = _scores_with_tiebreak(model, None, np.asarray(after))
    np.testing.assert_array_equal(result, np.ones(len(after)))
    assert model.calls == 1
