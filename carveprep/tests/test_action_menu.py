"""Check action menus, weighted support sampling and reference partitioning."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import Action, AdoptionRule, ErrorType, CARVEPrepConfig
from carveprep.core.adoption.adopt import _adopt_on_reference, acceptance_mask
from carveprep.core.allocation.record_allocator import allocate_records, menu_allowed
from carveprep.inference.support_replay import weighted_inclusion_draws
from carveprep.tests.conftest import make_evidence


def _evidence(n: int = 40, d: int = 4):
    """Create ten repairable records, ten other suspect records and twenty clean records."""
    tier = np.zeros((n, d))
    tier[:10, 1] = 2.6
    tier[10:20, 1] = 1.2
    evidence = make_evidence(tier)
    evidence.gate_passed[:10, 1] = True
    evidence.candidate[:10, 1] = "fixed"
    evidence.error_type[:10, 1] = ErrorType.TYPO
    evidence.error_type[10:20, 1] = ErrorType.TYPO
    return evidence


def _frame(n: int = 40, d: int = 4) -> pd.DataFrame:
    return pd.DataFrame({f"c{j}": [f"v{i % 3}" for i in range(n)] for j in range(d)})


def _values(n: int = 40) -> np.ndarray:
    """Assign the highest value to repair where possible and to downweighting otherwise."""
    values = np.zeros((n, 4))
    values[:20, int(Action.DOWNWEIGHT)] = 0.02
    values[:10, int(Action.REPAIR)] = 0.05
    values[:20, int(Action.DELETE)] = 0.01
    return values


def test_menu_allowed_keeps_retain_and_delete_everywhere():
    for menu in ("full", "delete_only", "no_downweight", "no_repair"):
        allowed = menu_allowed(menu)
        assert allowed[Action.RETAIN] and allowed[Action.DELETE]
    assert not menu_allowed("delete_only")[Action.REPAIR]
    assert not menu_allowed("delete_only")[Action.DOWNWEIGHT]
    assert not menu_allowed("no_downweight")[Action.DOWNWEIGHT]
    assert not menu_allowed("no_repair")[Action.REPAIR]
    with pytest.raises(AssertionError):
        menu_allowed("retain_only")


def test_the_menu_masks_the_argmax_of_the_value_rule():
    score = np.linspace(1.0, 0.0, 40)
    full = allocate_records(_frame(), _evidence(), score, 0.5, CARVEPrepConfig(action_menu="full"),
                            action_values=_values())
    assert (full.action[:10] == Action.REPAIR).all()
    assert (full.action[10:20] == Action.DOWNWEIGHT).all()
    delete_only = allocate_records(_frame(), _evidence(), score, 0.5,
                                   CARVEPrepConfig(action_menu="delete_only"), action_values=_values())
    assert set(np.unique(delete_only.action)) <= {int(Action.RETAIN), int(Action.DELETE)}
    assert (delete_only.action[:20] == Action.DELETE).all()
    assert (delete_only.sample_weight[:20] == 0.0).all()
    no_down = allocate_records(_frame(), _evidence(), score, 0.5,
                               CARVEPrepConfig(action_menu="no_downweight"), action_values=_values())
    assert (no_down.action[:10] == Action.REPAIR).all()
    assert (no_down.action[10:20] == Action.DELETE).all()
    assert not ((no_down.sample_weight > 0) & (no_down.sample_weight < 1)).any()
    no_repair = allocate_records(_frame(), _evidence(), score, 0.5,
                                 CARVEPrepConfig(action_menu="no_repair"), action_values=_values())
    assert (no_repair.action[:20] == Action.DOWNWEIGHT).all()
    assert (no_repair.repaired.to_numpy() == _frame().to_numpy()).all()


def test_the_menu_also_binds_the_evidence_rule():
    score = np.linspace(1.0, 0.0, 40)
    cfg = CARVEPrepConfig(action_menu="delete_only", action_rule="evidence")
    result = allocate_records(_frame(), _evidence(), score, 0.5, cfg)
    assert set(np.unique(result.action)) <= {int(Action.RETAIN), int(Action.DELETE)}
    cfg = CARVEPrepConfig(action_menu="no_repair", action_rule="evidence")
    result = allocate_records(_frame(), _evidence(), score, 0.5, cfg)
    assert (result.action[:10] == Action.DOWNWEIGHT).all()


def test_weighted_draws_follow_the_weights_and_keep_every_class():
    weights = np.array([1.0, 1.0, 0.0, 0.25, 0.25, 0.5, 1.0, 1.0])
    labels = np.array(["a", "a", "b", "b", "b", "b", "a", "a"])
    draws = weighted_inclusion_draws(weights, labels, 400, seed=3)
    assert len(draws) == 400
    hit = np.zeros(weights.size)
    for positions in draws:
        hit[positions] += 1
        assert 2 not in positions                          # Exclude deleted records.
        assert (labels[positions] == "b").sum() >= 2       # Include additional examples of class b.
    frequency = hit / 400
    assert frequency[0] == frequency[1] == 1.0
    assert abs(frequency[5] - 0.5) < 0.1 or frequency[5] > 0.5
    assert (weighted_inclusion_draws(np.ones(5), None, 3, 0)[0] == np.arange(5)).all()
    assert len(weighted_inclusion_draws(np.array([1.0, 0.0, 1.0]), None, 3, 0)) == 1


def test_acceptance_mask_is_seeded_and_holds_the_requested_share():
    assert acceptance_mask(100, 0.0, 0) is None
    mask = acceptance_mask(100, 0.4, 5)
    assert mask.sum() == 40 and mask.shape == (100,)
    assert (mask == acceptance_mask(100, 0.4, 5)).all()
    assert not (mask == acceptance_mask(100, 0.4, 6)).all()


def test_the_sweep_scores_on_the_development_share_and_tests_on_the_frozen_share():
    reference = pd.DataFrame({"x": np.arange(100), "y": ["p", "q"] * 50})
    cfg = CARVEPrepConfig(acceptance_fraction=0.4, adoption_rule=AdoptionRule.CERTIFIED, adopt_eps=0.0,
                          seed=1)
    held = acceptance_mask(100, 0.4, 1)
    base = np.zeros(100)
    good = np.zeros(100)
    good[held] = 1.0                       # Improve all frozen scores and leave development scores unchanged.
    vectors = {"nofix": base, "good": good}

    def scorer(table, weights, reference_df, label, task, feats):
        return vectors[str(table.attrs["name"])]

    candidates = {}
    for name in vectors:
        table = reference.copy()
        table.attrs["name"] = name
        candidates[name] = (table, None)
    chosen, scores = _adopt_on_reference(candidates, reference, "y", "classification", ["x"], cfg, scorer)
    assert chosen == "good"
    assert scores["good"] == 0.0 and scores["nofix"] == 0.0     # Zero gain on the development subset.
    assert scores["good|evalue"] >= 1 / cfg.adopt_delta


def test_feature_mixture_leaves_the_label_alone():
    from posttrain.tabpfn_lane.common import error_spec
    spec = error_spec("feature_mixture", 0.3)
    assert "label_noise" not in spec and set(spec) == {"fd_violation", "typo", "missing"}
    assert error_spec("mixture", 0.3)["label_noise"] == 0.3


def test_a_frame_carrying_the_frozen_share_is_read_before_the_seeded_mask():
    reference = pd.DataFrame({"x": np.arange(50), "y": ["p", "q"] * 25})
    reference.attrs["acceptance_mask"] = np.array([False] * 30 + [True] * 20)
    cfg = CARVEPrepConfig(acceptance_fraction=0.4, adoption_rule=AdoptionRule.CERTIFIED, adopt_eps=0.0, seed=3)
    base = np.zeros(50)
    good = np.zeros(50)
    good[30:] = 1.0
    vectors = {"nofix": base, "good": good}

    def scorer(table, weights, reference_df, label, task, feats):
        return vectors[str(table.attrs["name"])]

    candidates = {}
    for name in vectors:
        table = reference.copy()
        table.attrs["name"] = name
        candidates[name] = (table, None)
    chosen, scores = _adopt_on_reference(candidates, reference, "y", "classification", ["x"], cfg, scorer)
    assert chosen == "good" and scores["good"] == 0.0


def test_next_prior_modes():
    from carveprep.training.closed_loop import RoundRecord, next_prior
    prior = np.linspace(0, 1, 20)
    record = RoundRecord(round=0, chosen_policy="p", counts={}, ref_acc=0.5, test_acc=0.5, wall_seconds=1.0,
                         updated_prior=prior)
    assert next_prior(record, CARVEPrepConfig(feedback_mode="real"), 0) is prior
    assert next_prior(record, CARVEPrepConfig(feedback_mode="frozen"), 0) is None
    shuffled = next_prior(record, CARVEPrepConfig(feedback_mode="shuffled"), 0)
    assert sorted(shuffled) == sorted(prior) and not np.array_equal(shuffled, prior)
    with pytest.raises(AssertionError):
        next_prior(record, CARVEPrepConfig(feedback_mode="other"), 0)


def test_envelope_menu_membership_reads_the_candidate_table_and_weights():
    from posttrain.tabpfn_lane.f7_envelope import composition, menus_of
    dirty = pd.DataFrame({"a": ["x", "y", "z", "w"], "b": ["1", "2", "3", "4"]})
    retain = composition(dirty, None, dirty)
    assert retain == {"n_rows": 4, "n_repaired": 0, "n_deleted": 0, "n_downweighted": 0}
    assert set(menus_of(retain)) == {"full", "delete_only", "no_downweight", "no_repair"}
    deleted = composition(dirty, np.array([1.0, 0.0, 1.0, 0.0]), dirty)
    assert deleted["n_deleted"] == 2 and set(menus_of(deleted)) == {"full", "delete_only", "no_downweight", "no_repair"}
    weighted = composition(dirty, np.array([1.0, 0.25, 1.0, 0.0]), dirty)
    assert weighted["n_downweighted"] == 1 and set(menus_of(weighted)) == {"full", "no_repair"}
    written = dirty.copy(); written.loc[0, "a"] = "fixed"
    repaired = composition(written, None, dirty)
    assert repaired["n_repaired"] == 1 and set(menus_of(repaired)) == {"full", "no_downweight"}
    both = composition(written, np.array([1.0, 0.25, 1.0, 0.0]), dirty)
    assert set(menus_of(both)) == {"full"}


def test_fixed_menu_variants_share_one_evidence_collection_and_differ_only_in_the_menu():
    from posttrain.tabpfn_lane import f5_action_ablation as f5
    assert {"fixed_full", "fixed_delete_only", "fixed_no_downweight", "fixed_no_repair"} <= set(f5.BUILDERS)
    calls = []

    class FakeAllocation:
        def __init__(self, menu):
            self.menu = menu
            self.action = np.zeros(4, dtype=np.int8)
            self.sample_weight = np.ones(4)
            self.repaired = pd.DataFrame({"a": ["x"] * 4, "y": ["p", "q"] * 2})
            self.n_repair_downweighted = 0

        def counts(self):
            calls.append(self.menu)
            return {"n_retain": 4}

    class Ctx:
        cleaning_fraction = 0.3
        scratch: dict = {}
        info: dict = {}

        class blob:
            label_column = "y"
    ctx = Ctx()
    for menu in ("full", "delete_only", "no_repair"):
        ctx.scratch[f"deployed_allocation:{menu}"] = FakeAllocation(menu)
    for menu in ("full", "delete_only", "no_repair"):
        table, _y, weight = f5._fixed_menu(ctx, menu)
        assert ctx.info["chosen_policy"] == f"fixed:{menu}@0.3"
        assert len(table) == 4 and weight.shape == (4,)
    assert calls == ["full", "delete_only", "no_repair"], "each menu reads its own cached allocation"
