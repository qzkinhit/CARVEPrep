"""Check which reference records are used for screening and acceptance."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import AdoptionRule, CARVEPrepConfig
from carveprep.core.adoption.adopt import acceptance_mask
from posttrain.tabpfn_lane.common import reference_split, training_reference


def _frame(n: int = 500) -> pd.DataFrame:
    return pd.DataFrame({"x": np.arange(n), "y": ["a", "b"] * (n // 2)})


def test_the_split_is_seeded_disjoint_and_covers_the_frame():
    frame = _frame()
    cfg = CARVEPrepConfig(acceptance_fraction=0.4, seed=11)
    development, acceptance = reference_split(frame, cfg)
    assert len(development) == 300 and len(acceptance) == 200
    assert set(development.x) | set(acceptance.x) == set(frame.x)
    assert not (set(development.x) & set(acceptance.x)), "the two parts must be disjoint"
    again = reference_split(frame, cfg)
    assert list(again[0].x) == list(development.x), "the split is fixed by the seed"
    other = reference_split(frame, cfg.with_updates(seed=12))
    assert list(other[0].x) != list(development.x), "a different seed draws a different split"


def test_no_split_returns_the_whole_frame_and_no_acceptance_part():
    frame = _frame(100)
    development, acceptance = reference_split(frame, CARVEPrepConfig(acceptance_fraction=0.0))
    assert acceptance is None and len(development) == 100
    assert acceptance_mask(100, 0.0, 0) is None


def test_the_final_run_early_stops_on_the_development_part_alone():
    frame = _frame()
    cfg = CARVEPrepConfig(acceptance_fraction=0.4, seed=3)

    class Split:
        reference_df = frame
    used = training_reference(Split(), cfg)
    _development, acceptance = reference_split(frame, cfg)
    assert len(used) == 300
    assert not (set(used.x) & set(acceptance.x)), "no acceptance record may select a checkpoint"
    assert len(training_reference(Split(), CARVEPrepConfig(acceptance_fraction=0.0))) == 500


def test_the_facade_screens_on_development_and_tests_on_acceptance(monkeypatch):
    from carveprep.core.adoption.adopt import _adopt_on_reference
    development, acceptance = pd.DataFrame({"x": np.arange(30), "y": ["a", "b"] * 15}), \
        pd.DataFrame({"x": np.arange(100, 120), "y": ["a", "b"] * 10})
    joined = pd.concat([development, acceptance], ignore_index=True)
    joined.attrs["acceptance_mask"] = np.concatenate([np.zeros(30, dtype=bool), np.ones(20, dtype=bool)])
    cfg = CARVEPrepConfig(acceptance_fraction=0.4, adoption_rule=AdoptionRule.CERTIFIED, adopt_eps=0.0, seed=5)
    # dev_only leads on development; winner leads on acceptance.
    rows = {"nofix": np.zeros(50), "winner": np.concatenate([np.zeros(30), np.ones(20)]),
            "dev_only": np.concatenate([np.ones(30), np.zeros(20)])}
    seen = []

    def scorer(table, weights, reference_df, label, task, feats):
        seen.append(len(reference_df))
        return rows[str(table.attrs["name"])]

    candidates = {}
    for name in rows:
        table = joined.copy()
        table.attrs["name"] = name
        candidates[name] = (table, None)
    chosen, scores = _adopt_on_reference(candidates, joined, "y", "classification", ["x"], cfg, scorer)
    assert set(seen) == {50}, "the probe scores every record once; the split is applied afterwards"
    assert chosen == "winner", "the adoption test reads the acceptance records"
    assert scores["winner"] == 0.0 and scores["dev_only"] == 1.0, "reported scores are the development part"
    assert scores["winner|evalue"] >= 1 / cfg.adopt_delta


def test_a_degenerate_share_falls_back_to_the_whole_frame():
    from carveprep.core.adoption.adopt import _adopt_on_reference
    frame = pd.DataFrame({"x": np.arange(10), "y": ["a", "b"] * 5})
    frame.attrs["acceptance_mask"] = np.zeros(10, dtype=bool)
    cfg = CARVEPrepConfig(acceptance_fraction=0.4, seed=1)
    rows = {"nofix": np.zeros(10), "good": np.ones(10)}

    def scorer(table, weights, reference_df, label, task, feats):
        return rows[str(table.attrs["name"])]

    candidates = {}
    for name in rows:
        table = frame.copy()
        table.attrs["name"] = name
        candidates[name] = (table, None)
    chosen, scores = _adopt_on_reference(candidates, frame, "y", "classification", ["x"], cfg, scorer)
    assert chosen == "good" and scores["good"] == 1.0


def test_the_acceptance_share_must_leave_development_records():
    with pytest.raises(AssertionError):
        acceptance_mask(3, 0.99, 0)
    with pytest.raises(AssertionError):
        acceptance_mask(100, 1.0, 0)


def test_diagnostic_keys_never_enter_the_shortlist():
    from carveprep.core.adoption.adopt import probe_order, topk_candidates
    scores = {"nofix": 0.80, "carveprep@0.3": 0.86, "carveprep@0.2": 0.84, "prior_delete@0.3": 0.83,
              "influence@0.3": 0.10, "carveprep@0.3|evalue": 249028.9, "carveprep@0.2|evalue": 1.6,
              "n_finetuned": 8, "finetune_seconds": 912.4}
    shortlist = topk_candidates(scores, 3)
    assert shortlist[0] == "nofix"
    assert set(shortlist[1:4]) == {"carveprep@0.3", "carveprep@0.2", "prior_delete@0.3"}
    assert "influence@0.3" in shortlist, "the mandatory selectors stay on the shortlist"
    assert not any("|" in name for name in shortlist)
    assert not any(name in ("n_finetuned", "finetune_seconds") for name in shortlist)
    names = ["nofix", "carveprep@0.3", "carveprep@0.2", "prior_delete@0.3", "influence@0.3"]
    # The post-training budget counts candidates in addition to NoFix.
    order = probe_order(scores, names, 3)
    assert order[0] == "nofix" and len(order) == 4
    assert set(order) <= set(names), "probe order may only contain real candidates"
    assert order[1:] == ["carveprep@0.3", "carveprep@0.2", "prior_delete@0.3"], "ranked by score"
