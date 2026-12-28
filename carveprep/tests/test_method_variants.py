"""Test label checks after repair, residual weights, repair budgets and probe ordering."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.api.carveprep import CARVEPrep
from carveprep.config import Action, ErrorType, CARVEPrepConfig, PriorBackend
from carveprep.core.adoption.adopt import probe_order
from carveprep.core.allocation.record_allocator import allocate_records
from carveprep.tests.conftest import make_evidence
from carveprep.utils.contracts import DatasetBlob

N_GROUPS = 10
PER_GROUP = 4


def _grade_table() -> pd.DataFrame:
    """Build records where code determines grade and grade determines the label."""
    code, grade, label = [], [], []
    for k in range(N_GROUPS):
        code += [f"g{k:02d}"] * PER_GROUP
        grade += (["a"] if k % 2 == 0 else ["b"]) * PER_GROUP
        label += (["pos"] if k % 2 == 0 else ["neg"]) * PER_GROUP
    return pd.DataFrame({"code": code, "grade": grade, "label": label})


def _damaged_feature_blob() -> tuple[DatasetBlob, pd.DataFrame]:
    """A table whose first record has one repairable grade cell and a correct label."""
    clean = _grade_table()
    dirty = clean.copy()
    dirty.iat[0, dirty.columns.get_loc("grade")] = "b"
    blob = DatasetBlob(name="grades", dirty=dirty, clean=clean, fds=[("code", "grade")],
                       label_column="label", task_type="classification", feature_columns=["grade"])
    return blob, clean


@pytest.fixture(scope="module")
def damaged_feature():
    """The blob, its clean reference frame and the config the two label tests share."""
    blob, clean = _damaged_feature_blob()
    cfg = CARVEPrepConfig(prior_backend=PriorBackend.LOGREG, device="cpu", adoption_probe="proxy", seed=0)
    return blob, clean, cfg


def test_the_gate_verified_candidate_restores_the_damaged_cell(damaged_feature):
    blob, clean, cfg = damaged_feature
    evidence = CARVEPrep(cfg).collect(blob, reference_frame=clean)
    column = blob.dirty.columns.get_loc("grade")
    assert evidence.gate_passed[0, column]
    assert evidence.candidate[0, column] == "a"


def test_label_after_repair_spares_a_record_whose_only_defect_is_a_repairable_cell(damaged_feature):
    blob, clean, cfg = damaged_feature
    contradicted_now = CARVEPrep(cfg).collect(blob, reference_frame=clean).label_contradicted
    contradicted_after = CARVEPrep(cfg.with_updates(label_after_repair=True)).collect(
        blob, reference_frame=clean).label_contradicted
    assert contradicted_now is not None and contradicted_after is not None
    assert contradicted_now[0], "the damaged feature cell must read as a wrong label without the flag"
    assert not contradicted_after[0], "the repaired feature cell must clear the label under the flag"
    assert not contradicted_now[1:].any() and not contradicted_after[1:].any()


def test_label_after_repair_leaves_the_undamaged_records_untouched(damaged_feature):
    blob, clean, cfg = damaged_feature
    base = CARVEPrep(cfg).collect(blob, reference_frame=clean)
    after = CARVEPrep(cfg.with_updates(label_after_repair=True)).collect(blob, reference_frame=clean)
    assert np.allclose(base.record_prior[1:], after.record_prior[1:])
    assert after.record_prior[0] < base.record_prior[0]


def _partial_repair_evidence(n: int = 6, d: int = 3):
    """Construct a partially repaired record and a fully repaired record."""
    tier = np.zeros((n, d))
    tier[0, 1] = 2.5          # gate-verified candidate
    tier[0, 2] = 1.2          # Suspect cell without a structural violation.
    tier[1, 1] = 2.5
    error_type = np.zeros((n, d), dtype=np.int8)
    error_type[0, 1] = int(ErrorType.TYPO)
    error_type[0, 2] = int(ErrorType.OUTLIER)
    error_type[1, 1] = int(ErrorType.TYPO)
    gate = np.zeros((n, d), dtype=bool)
    gate[0, 1] = True
    gate[1, 1] = True
    candidate = np.full((n, d), None, dtype=object)
    candidate[0, 1] = "fixed"
    candidate[1, 1] = "fixed"
    return make_evidence(tier, candidate=candidate, gate=gate, error_type=error_type)


def _partial_repair_frame(n: int = 6, d: int = 3) -> pd.DataFrame:
    """A table of the shape the staged evidence describes."""
    return pd.DataFrame({f"c{j}": [f"v{i}{j}" for i in range(n)] for j in range(d)})


def test_repair_downweight_prices_the_suspicion_a_repair_leaves_behind():
    evidence = _partial_repair_evidence()
    frame = _partial_repair_frame()
    score = np.array([0.8, 0.8, 0.0, 0.0, 0.0, 0.0])
    cfg = CARVEPrepConfig(repair_downweight=True)
    result = allocate_records(frame, evidence, score, 1.0, cfg, fds=[])
    assert result.action[0] == Action.REPAIR and result.action[1] == Action.REPAIR
    assert result.sample_weight[0] == pytest.approx(max(1.0 - cfg.downweight_slope * 0.8, cfg.min_weight))
    assert result.sample_weight[0] < 1.0
    assert result.sample_weight[1] == 1.0
    assert result.n_repair_downweighted == 1
    assert result.flagged[0, 1] and result.flagged[1, 1], "a downweighted repair still writes its candidate"


def test_repair_downweight_can_be_switched_off():
    result = allocate_records(_partial_repair_frame(), _partial_repair_evidence(),
                              np.array([0.8, 0.8, 0.0, 0.0, 0.0, 0.0]), 1.0,
                              CARVEPrepConfig(repair_free_budget=False, action_rule="evidence",
                                         repair_downweight=False))
    assert np.all(result.sample_weight[:2] == 1.0)
    assert result.n_repair_downweighted == 0

def test_repair_free_budget_writes_a_verified_repair_outside_the_budget():
    evidence = _partial_repair_evidence()
    frame = _partial_repair_frame()
    score = np.array([0.9, 0.5, 0.0, 0.0, 0.0, 0.0])
    fraction = 1.0 / len(frame)                       # the budget reaches record 0 alone
    base = allocate_records(frame, evidence, score, fraction, CARVEPrepConfig(repair_free_budget=False, action_rule="evidence"), fds=[])
    assert base.action[1] == Action.RETAIN
    assert not base.flagged[1].any(), "outside the budget no cell is written today"

    freed = allocate_records(frame, evidence, score, fraction,
                             CARVEPrepConfig(repair_free_budget=True), fds=[])
    assert freed.action[1] == Action.REPAIR
    assert freed.sample_weight[1] == 1.0
    assert freed.flagged[1, 1], "the gate-verified candidate is written off budget"
    assert freed.repaired.iat[1, 1] == "fixed"
    assert freed.action[0] == Action.REPAIR, "the record inside the budget is unaffected"


def test_repair_free_budget_still_deletes_a_rejected_label():
    evidence = _partial_repair_evidence()
    evidence.label_contradicted = np.array([True, False, False, False, False, False])
    result = allocate_records(_partial_repair_frame(), evidence,
                              np.array([0.9, 0.5, 0.0, 0.0, 0.0, 0.0]), 1.0,
                              CARVEPrepConfig(repair_free_budget=True), fds=[])
    assert result.action[0] == Action.DELETE and result.sample_weight[0] == 0.0
    assert not result.flagged[0].any()
    assert result.action[1] == Action.REPAIR


def test_probe_order_keeps_every_candidate_and_puts_the_unscored_last():
    scores = {"nofix": 0.5, "a": 0.7, "b": 0.9, "c": None}
    names = ["nofix", "a", "b", "c"]
    assert probe_order(scores, names, 8) == ["nofix", "b", "a", "c"]
    assert probe_order(scores, names, 2) == ["nofix", "b", "a"]
    assert probe_order(scores, names, 0) == ["nofix"]


def test_every_variant_has_a_builder() -> None:
    from posttrain.tabpfn_lane.f5_action_ablation import BUILDERS, VARIANTS
    assert set(VARIANTS) <= set(BUILDERS), sorted(set(VARIANTS) - set(BUILDERS))
