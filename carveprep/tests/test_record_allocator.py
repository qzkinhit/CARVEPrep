"""Check the four actions and the record budget on synthetic and loaded data."""
from __future__ import annotations

import numpy as np

from carveprep.config import Action, ErrorType, CARVEPrepConfig
from carveprep.core.allocation.budget import fraction_grid, optimal_fraction, quadratic_curve
from carveprep.core.allocation.record_allocator import allocate_records
from carveprep.tests.conftest import make_evidence


def _staged_evidence(n: int = 40, d: int = 4):
    """Ten repairable records, ten deletable, ten downweightable, ten clean."""
    tier = np.zeros((n, d))
    tier[:10, 1] = 2.6                       # Validated repair.
    tier[10:20, 2] = 1.4                     # two unresolved structural violations
    tier[10:20, 3] = 1.4
    tier[20:30, 1] = 1.2                     # Unresolved violation.
    evidence = make_evidence(tier)
    evidence.gate_passed[:10, 1] = True
    evidence.candidate[:10, 1] = "fixed"
    evidence.error_type[:10, 1] = ErrorType.TYPO
    evidence.error_type[10:20, 2] = ErrorType.FD_VIOLATION
    evidence.error_type[10:20, 3] = ErrorType.FD_VIOLATION
    evidence.error_type[20:30, 1] = ErrorType.FD_VIOLATION
    return evidence


def test_each_action_branch_is_reached_and_writes_only_where_it_should():
    from carveprep.tests.conftest import make_fd_table
    evidence = _staged_evidence()
    frame = make_fd_table(n_groups=10, per_group=4).head(40).reset_index(drop=True)
    frame = frame.iloc[:, :4]
    score = np.linspace(1.0, 0.0, len(frame))
    cfg = CARVEPrepConfig(repair_free_budget=False, action_rule="evidence")
    result = allocate_records(frame, evidence, score, 1.0, cfg)
    counts = result.counts()
    assert counts["n_repair"] == 10
    assert counts["n_delete"] == 10
    assert counts["n_downweight"] == 10
    assert counts["n_retain"] == 10
    assert np.all(result.sample_weight[result.action == Action.DELETE] == 0.0)
    assert np.all(result.sample_weight[result.action == Action.REPAIR] == 1.0)
    downweighted = result.sample_weight[result.action == Action.DOWNWEIGHT]
    assert np.all((downweighted >= cfg.min_weight) & (downweighted < 1.0))
    changed = result.flagged
    assert changed[:10, 1].all()
    assert not changed[10:].any(), "no cell outside a repair record may be written"


def test_a_contradicted_label_is_deleted_and_not_repaired():
    from carveprep.tests.conftest import make_fd_table
    evidence = _staged_evidence()
    contradicted = np.zeros(40, dtype=bool)
    contradicted[:5] = True
    evidence.label_contradicted = contradicted
    frame = make_fd_table(n_groups=10, per_group=4).head(40).reset_index(drop=True).iloc[:, :4]
    score = np.linspace(1.0, 0.0, len(frame))
    result = allocate_records(frame, evidence, score, 1.0, CARVEPrepConfig(repair_free_budget=False, action_rule="evidence"))
    assert np.all(result.action[:5] == Action.DELETE)
    assert np.all(result.sample_weight[:5] == 0.0)
    assert np.all(result.action[5:10] == Action.REPAIR)
    assert not result.flagged[:5].any(), "a deleted record must not receive a candidate value"
    assert result.counts()["n_delete"] == 15


def test_a_contradicted_label_is_deleted_under_the_value_rule():
    from carveprep.tests.conftest import make_fd_table
    evidence = _staged_evidence()
    contradicted = np.zeros(40, dtype=bool)
    contradicted[:5] = True
    evidence.label_contradicted = contradicted
    frame = make_fd_table(n_groups=10, per_group=4).head(40).reset_index(drop=True).iloc[:, :4]
    values = np.zeros((40, 4), dtype=float)
    values[:, int(Action.REPAIR)] = 1.0        # Set repair to the maximum value for each record.
    result = allocate_records(frame, evidence, np.linspace(1.0, 0.0, 40), 1.0, CARVEPrepConfig(repair_free_budget=False, action_rule="evidence"),
                              action_values=values)
    assert np.all(result.action[:5] == Action.DELETE)
    assert np.all(result.action[5:10] == Action.REPAIR)


def test_the_budget_caps_the_number_of_acted_records():
    from carveprep.tests.conftest import make_fd_table
    evidence = _staged_evidence()
    frame = make_fd_table(n_groups=10, per_group=4).head(40).reset_index(drop=True).iloc[:, :4]
    score = np.linspace(1.0, 0.0, len(frame))
    for fraction in (0.0, 0.25, 0.5, 1.0):
        result = allocate_records(frame, evidence, score, fraction, CARVEPrepConfig(repair_free_budget=False, action_rule="evidence"))
        acted = int((result.action != Action.RETAIN).sum())
        assert acted <= int(np.ceil(fraction * len(frame)))
    zero = allocate_records(frame, evidence, score, 0.0, CARVEPrepConfig(repair_free_budget=False, action_rule="evidence"))
    assert int((zero.action != Action.RETAIN).sum()) == 0
    assert np.all(zero.sample_weight == 1.0)


def test_downweight_follows_the_configured_curve():
    from carveprep.tests.conftest import make_fd_table
    n = 40
    tier = np.zeros((n, 4))
    tier[:, 1] = 1.2
    evidence = make_evidence(tier)
    evidence.error_type[:, 1] = ErrorType.FD_VIOLATION
    frame = make_fd_table(n_groups=10, per_group=4).head(n).reset_index(drop=True).iloc[:, :4]
    score = np.linspace(0.0, 1.0, n)
    cfg = CARVEPrepConfig(repair_free_budget=False, action_rule="evidence")
    result = allocate_records(frame, evidence, score, 1.0, cfg)
    expected = np.clip(1.0 - cfg.downweight_slope * score, cfg.min_weight, 1.0)
    acted = result.action == Action.DOWNWEIGHT
    assert np.allclose(result.sample_weight[acted], expected[acted])


def test_quadratic_curve_recovers_a_known_parabola():
    fractions = np.linspace(0, 1, 11)
    utility = 0.70 + 0.40 * fractions - 0.50 * fractions ** 2
    coef, r2 = quadratic_curve(fractions, utility)
    assert np.allclose(coef, [0.70, 0.40, -0.50], atol=1e-8)
    assert r2 > 0.999
    assert abs(optimal_fraction(coef) - 0.40) < 1e-6
    assert 0.0 <= optimal_fraction(coef) <= 1.0


def test_fraction_grid_comes_from_the_config():
    cfg = CARVEPrepConfig(cleaning_fractions=(0.2, 0.5))
    assert tuple(fraction_grid(cfg)) == (0.2, 0.5)


def test_contradicted_record_without_suspect_cells_is_deleted():
    import pandas as pd
    n, d = 6, 2
    df = pd.DataFrame({"a": list("uvwxyz"), "b": list("mnopqr")})
    evidence = make_evidence(np.zeros((n, d)), contradicted=[True, False, False, False, False, False])
    score = np.array([1.0, 0.1, 0.1, 0.1, 0.1, 0.1])
    result = allocate_records(df, evidence, score, 0.3, CARVEPrepConfig(repair_free_budget=False, action_rule="evidence"), fds=[])
    assert result.sample_weight[0] == 0.0
    assert (result.sample_weight[1:] == 1.0).all()
