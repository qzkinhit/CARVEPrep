"""Check the optional experiment settings and their defaults."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import CARVEPrepConfig, ConsumerEnd, PriorBackend
from carveprep.core.adoption.adopt import matched_shortlist, topk_candidates
from carveprep.core.adoption.candidate_policies import (PolicyMeta, apply_candidate_pool, capped_repair_candidate,
                                                       intervened_records)
from carveprep.utils.contracts import DatasetBlob
from posttrain.tabpfn_lane.common import (Split, StrategyContext, _carveprep_prefix, _inject_training_default,
                                          error_spec, inject_training, label_pairflip, training_blob)
from posttrain.tabpfn_lane.f5_action_ablation import BUILDERS


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    city = rng.choice(["a", "b", "c", "d"], n)
    state = np.array([{"a": "x", "b": "x", "c": "y", "d": "z"}[c] for c in city])
    return pd.DataFrame({"city": city, "state": state, "name": [f"n{i % 37}" for i in range(n)],
                         "amount": rng.normal(10, 2, n).round(2), "label": rng.choice(["p", "q", "r"], n)})


def _split(frame):
    return Split(train_df=frame, y_train=frame["label"].astype(str).to_numpy(), test_X=frame.drop(columns="label"),
                 test_y=frame["label"].astype(str).to_numpy(), reference_df=frame.iloc[:50].reset_index(drop=True))


def test_f5_cache_separates_action_rules():
    frame = _frame()
    split = _split(frame)
    blob = DatasetBlob("cities", frame, frame, [("city", "state")], "label", "classification",
                       list(split.test_X.columns))
    dirty, truth = inject_training(split, error_spec("mixture", 0.4), 0, blob.fds, blob.label_column)
    cfg = CARVEPrepConfig(device="cpu", prior_backend=PriorBackend.LOGREG, value_episodes=1)
    ctx = StrategyContext(blob, split, dirty, truth, cfg, consumer=ConsumerEnd.SUPPORT_SET)
    BUILDERS["four_actions"](ctx)
    assert ctx.info["_records"].label_contradicted.any()
    assert "v_delete" in ctx.info["_records"]
    BUILDERS["evidence_rule"](ctx)
    assert "v_delete" not in ctx.info["_records"]
    assert len(ctx.scratch["carveprep_prefix"]) == 2

    training = training_blob(ctx)
    full, fitted = _carveprep_prefix(ctx, cfg, training)
    repeated, _ = _carveprep_prefix(ctx, cfg.with_updates(adoption_topk=5), training)
    assert repeated is full
    rules, plain = _carveprep_prefix(ctx, fitted.with_updates(action_rule="evidence"), training)
    assert rules is not full and "action_values" not in plain.extra
    assert "action_values" in fitted.extra
    after_repair, _ = _carveprep_prefix(ctx, plain.with_updates(label_after_repair=True), training)
    assert after_repair is not rules


def test_error_spec_recipe():
    assert error_spec("heavy_outlier+label_pairflip", 0.4) == {"heavy_outlier": 0.4, "label_pairflip": 0.4}
    assert error_spec("mixture", 0.4) == {k: 0.4 for k in ("fd_violation", "typo", "missing", "label_noise")}
    assert error_spec("typo", 0.2) == {"typo": 0.2}


def test_default_injection_unchanged_with_stats():
    frame = _frame()
    split = _split(frame)
    fds = [("city", "state")]
    a, ta = _inject_training_default(split, error_spec("mixture", 0.4), 3, fds, "label")
    b, tb = inject_training(split, error_spec("mixture", 0.4), 3, fds, "label")
    stats: dict = {}
    c, tc = inject_training(split, error_spec("mixture", 0.4), 3, fds, "label", stats=stats)
    assert a.astype(str).equals(b.astype(str)) and a.astype(str).equals(c.astype(str))
    assert (ta == tb).all() and (ta == tc).all()
    assert set(stats["cells_per_family"]) == {"fd_violation", "typo", "missing", "label_noise"}
    assert stats["label_err_rate"] == pytest.approx(stats["cells_per_family"]["label_noise"] / len(frame), abs=1e-4)


def test_pairflip_is_a_fixed_map():
    frame = _frame()
    out, mask = label_pairflip(frame, 0.4, 5, "label")
    changed = out["label"].astype(str) != frame["label"].astype(str)
    assert int(changed.sum()) == int(0.4 * len(frame))
    pairs = set(zip(frame["label"][changed], out["label"][changed]))
    assert pairs <= {("p", "q"), ("q", "r"), ("r", "p")}
    assert mask[:, list(frame.columns).index("label")].sum() == changed.sum()


def test_recipe_injection_reports_families():
    frame = _frame()
    stats: dict = {}
    dirty, truth = inject_training(_split(frame), error_spec(
        "heavy_outlier+unit_inconsistency+cross_column_dependency+label_pairflip", 0.4), 1, [("city", "state")],
        "label", stats=stats)
    assert stats["families_unhostable"] == []
    per = stats["cells_per_family"]
    assert per["label_pairflip"] == int(0.4 * len(frame))
    assert per["heavy_outlier"] > 0 and per["unit_inconsistency"] > 0 and per["cross_column_dependency"] > 0
    assert truth.sum() == stats["feature_cells_changed"] + per["label_pairflip"]


class _Evidence:
    def __init__(self, n, d, seed=0):
        rng = np.random.default_rng(seed)
        self.gate_passed = rng.random((n, d)) < 0.2
        self.candidate = np.full((n, d), "fixed", dtype=object)


def test_capped_composite_respects_budget():
    frame = _frame(300)
    evidence = _Evidence(*frame.shape)
    score = np.random.default_rng(1).random(len(frame))
    table, weights, detail = capped_repair_candidate(frame, evidence, score, 0.3)
    budget = int(np.ceil(0.3 * len(frame)))
    assert intervened_records(frame, table, weights) <= budget
    assert detail["deleted"] + detail["repaired"] <= budget and detail["deleted"] > 0 and detail["repaired"] > 0
    order = np.argsort(-score, kind="stable")[::-1]
    assert set(np.flatnonzero(weights == 0)) == set(order[:detail["deleted"]].tolist())


def test_within_budget_pool_drops_over_budget():
    frame = _frame(100)
    w_small = np.ones(100); w_small[:10] = 0
    w_big = np.ones(100); w_big[:60] = 0
    cands = {"nofix": (frame, None), "small": (frame, w_small), "big": (frame, w_big)}
    report: dict = {}
    cfg = CARVEPrepConfig(candidate_pool="within_budget", cleaning_fractions=(0.3,), extra={"pool_report": report})
    out = apply_candidate_pool(cands, frame, PolicyMeta("label", "classification", None, False), cfg, None, None)
    assert set(out) == {"nofix", "small"} and report["dropped"] == {"big": 60}


def test_named_pools():
    frame = _frame(50)
    cands = {"nofix": (frame, None), "carveprep@0.3": (frame, None), "influence@0.3": (frame, None),
             "bl_cleanlab": (frame, None), "blg_dsir@0.05": (frame, None)}
    meta = PolicyMeta("label", "classification", None, False)
    pick = lambda pool: set(apply_candidate_pool(dict(cands), frame, meta, CARVEPrepConfig(candidate_pool=pool),
                                                 None, None))
    assert pick("existing_only") == {"nofix", "influence@0.3", "bl_cleanlab", "blg_dsir@0.05"}
    assert pick("baselines_only") == {"nofix", "bl_cleanlab"}
    assert pick("baselines_grid") == {"nofix", "bl_cleanlab", "blg_dsir@0.05"}
    assert pick("union") == {"nofix", "carveprep@0.3", "influence@0.3", "bl_cleanlab"}


def test_matched_shortlist_counts():
    names = ["nofix", "carveprep@0.1", "carveprep@0.2", "carveprep@0.3", "prior_delete@0.3", "influence@0.3",
             "influence_repair@0.3", "rho_loss@0.3", "rho_loss_repair@0.3"]
    scores = {n: 0.5 + 0.01 * i for i, n in enumerate(names)}
    for k in (1, 2, 3):
        main = topk_candidates(scores, k, names)
        assert set(matched_shortlist(scores, len(main), names)) == set(main)
    scores["carveprep@0.2"] = 0.99
    main = topk_candidates(scores, 3, names)
    assert set(matched_shortlist(scores, len(main), names)) == set(main) and len(main) == 6
    other = ["nofix"] + [f"bl_{i}" for i in range(14)]
    s2 = {n: 0.5 + 0.01 * i for i, n in enumerate(other)}
    assert len(matched_shortlist(s2, 8, other)) == 8
    assert len(matched_shortlist(s2, 20, other)) == 15


class _NearestAdapter:
    """CPU stand-in for the in-context consumer: 1-nearest-neighbour on the fitted support."""

    def fit_icl(self, X, y):
        self.X, self.y = np.asarray(X, dtype=float), np.asarray(y).astype(str)
        self.classes_ = np.unique(self.y)

    def predict_proba(self, Q):
        Q = np.asarray(Q, dtype=float)
        d = ((Q[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2)
        nearest = self.y[d.argmin(axis=1)]
        return (nearest[:, None] == self.classes_[None, :]).astype(float)


def test_weighted_probe_caps_weights_above_one():
    from carveprep.core.adoption.icl_probe import icl_rowscores
    frame = _frame(120)
    reference = _frame(40, seed=9)
    rng = np.random.default_rng(3)
    w = rng.uniform(0.2, 3.0, len(frame))
    a = icl_rowscores(_NearestAdapter(), frame, w, reference, "label", weighted=True, draws=3, seed=7)
    b = icl_rowscores(_NearestAdapter(), frame, np.minimum(w, 1.0), reference, "label", weighted=True, draws=3, seed=7)
    assert a is not None and np.array_equal(a, b)
    w01 = rng.uniform(0.0, 1.0, len(frame))
    c = icl_rowscores(_NearestAdapter(), frame, w01, reference, "label", weighted=True, draws=3, seed=7)
    from carveprep.inference.support_replay import weighted_inclusion_draws
    assert c is not None and len(weighted_inclusion_draws(w01[w01 > 0], None, 3, 7)) == 3


def test_switches_default_to_off():
    cfg = CARVEPrepConfig()
    assert (cfg.candidate_pool, cfg.adoption_finalists, cfg.adoption_stage, cfg.value_inject_families) == (
        "main", 0, "two_stage", "")
    assert (cfg.external_repair_sources, cfg.external_repair_capped) == ("", False)
    from posttrain.tabpfn_lane.f2_equal_budget_main import FIELDS, build_parser
    args = build_parser().parse_args([])
    assert args.extended_logging is False and args.append_reference is False and args.native_dirty is False
    assert args.inject_stats is False
    assert args.reference_subsample is None and args.reference_noise is None and args.absorb_cached is None
    assert args.error_types == ["mixture"]
    assert "balanced_acc" not in FIELDS and "cell_err_rate" not in FIELDS
    from posttrain.tabpfn_lane.f5_action_ablation import FIELDS as F5_FIELDS, build_parser as f5_parser
    f5_args = f5_parser().parse_args([])
    assert f5_args.extended_logging is False and f5_args.artifacts_dir is None
    assert "balanced_acc" not in F5_FIELDS and "macro_f1" not in F5_FIELDS


def test_text_value_options_default_to_off(monkeypatch):
    from posttrain.llm_lane.common import STRATEGIES, text_config
    from posttrain.llm_lane.f8_text_equal_budget import DEFAULT_METHODS, parse_args
    assert text_config(0, "cpu", 0.3).action_rule == "evidence"
    assert {"carveprep_value", "carveprep_delonly", "carveprep_value_delonly"} <= set(STRATEGIES)
    assert not {"carveprep_value", "carveprep_delonly", "carveprep_value_delonly"} & set(DEFAULT_METHODS)
    monkeypatch.setattr("sys.argv", ["f8"])
    args = parse_args()
    assert args.artifacts_dir is None and args.delonly_plan_dir is None


def test_reference_subsets_are_nested_and_keep_classes():
    from posttrain.tabpfn_lane.reference_subsample import append_reference, plus_ref_name, subsample_reference
    frame = _frame(300).reset_index().rename(columns={"index": "row_id"})
    subsets = [subsample_reference(frame, "label", n, seed=2) for n in (25, 50, 100, 0)]
    ids = [set(s.frame["row_id"]) for s in subsets]
    assert all(a <= b for a, b in zip(ids, ids[1:]))
    assert [s.n for s in subsets] == [25, 50, 100, 300] and subsets[-1].frame.equals(frame)
    fits = [set(s.ref_fit["row_id"]) for s in subsets]
    assert all(a <= b for a, b in zip(fits, fits[1:]))
    for s in subsets:
        assert set(s.ref_fit["row_id"]) | set(s.ref_stop["row_id"]) == set(s.frame["row_id"])
        assert not set(s.ref_fit["row_id"]) & set(s.ref_stop["row_id"])
        assert s.missing == ()
    prepared = (frame, frame["label"].astype(str).to_numpy(), np.ones(len(frame)))
    table, labels, weights = append_reference(prepared, subsets[1].ref_fit, "label")
    assert len(table) == len(labels) == len(weights) == len(frame) + len(subsets[1].ref_fit)
    assert plus_ref_name("carveprep") == "carveprep_plus_ref"


def test_native_pool_differs_from_clean_on_error_cells_only():
    from posttrain.tabpfn_lane.common import build_split, native_training
    from tools.dataset_io import load_dataset
    blob = load_dataset("hospitals", max_rows=300, seed=0)
    split = build_split(blob, 0, 50)
    stats: dict = {}
    pool, truth = native_training(blob, split, 0, 50, stats=stats)
    assert pool.shape == split.train_df.shape == truth.shape
    same = pool.astype(str).to_numpy() == split.train_df.astype(str).to_numpy()
    assert (same | truth).all() and truth.any()
    assert stats["families_requested"] == ["native"]


def test_reference_noise_leaves_pool_and_test_untouched():
    from posttrain.tabpfn_lane.common import noisy_reference
    frame = _frame(200)
    split = _split(frame)
    stats: dict = {}
    noisy = noisy_reference(split, 0.2, 1, [("city", "state")], "label", stats=stats)
    assert noisy.train_df is split.train_df and noisy.test_y is split.test_y
    assert not noisy.reference_df.astype(str).equals(split.reference_df.astype(str))
    assert stats["label_err_rate"] > 0


def test_run_summary_default_pairs_and_paired_difference():
    from tools.summarize_runs import default_pairs, paired
    arms = ["carveprep", "carveprep[x]", "nofix", "nofix[x]", "ref_only[y]"]
    assert default_pairs(arms) == [("carveprep", "nofix"), ("carveprep[x]", "nofix[x]")]
    values = {"a": {("t", 0): {"mean3": 0.8}, ("t", 1): {"mean3": 0.6}, ("u", 0): {"mean3": 0.5}},
              "b": {("t", 0): {"mean3": 0.7}, ("t", 1): {"mean3": 0.7}, ("u", 0): {"mean3": 0.5}}}
    res = paired(values, "a", "b", "mean3", 200, np.random.default_rng(0))
    assert res["mean"] == pytest.approx(0.0) and res["n_cells"] == 3
    assert (res["cell_win"], res["cell_tie"], res["cell_loss"]) == (1, 1, 1)
    assert paired(values, "a", "missing", "mean3", 200, np.random.default_rng(0)) is None
