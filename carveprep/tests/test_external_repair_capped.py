"""Check the combined record budget for external repairs and deletions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.api._assemble import assemble_allocation
from carveprep.config import Action, CARVEPrepConfig, ErrorType
from carveprep.core.adoption.candidate_policies import (PolicyMeta, _anchor_spectrum, apply_candidate_pool,
                                                       external_repair_candidates, intervened_records)
from carveprep.utils.contracts import EvidenceMatrices

META = PolicyMeta("label", "classification", None, False)
FRACTIONS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
SOURCE = "jellyfish"


def _dirty(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": [f"a{i}" for i in range(n)], "b": [f"b{i % 7}" for i in range(n)],
                         "c": rng.integers(0, 50, n).astype(str), "label": rng.choice(["p", "q"], n)}, dtype=object)


def _external(dirty, step=1):
    """Rewrites column a on every ``step``-th record and also column b on every ``2 step``-th record."""
    table = dirty.copy()
    for i in range(0, len(dirty), step):
        table.iat[i, 0] = f"fixed{i}"
    for i in range(0, len(dirty), 2 * step):
        table.iat[i, 1] = f"fixed{i}"
    return table


def _spectrum(dirty, fractions=FRACTIONS):
    """carveprep@f deleting the first ceil(f n) records and downweighting one more."""
    out = {"nofix": (dirty, None)}
    for fraction in fractions:
        weights = np.ones(len(dirty))
        k = int(np.ceil(fraction * len(dirty)))
        weights[:k] = 0.0
        weights[k] = 0.5
        out[f"carveprep@{fraction}"] = (dirty, weights)
    return out


def _cfg(table, weights=None, pool="within_budget", capped=True, report=None, fractions=FRACTIONS):
    return CARVEPrepConfig(candidate_pool=pool, cleaning_fractions=fractions, external_repair_sources=SOURCE,
                           external_repair_capped=capped,
                           extra={"external_repair_tables": {SOURCE: (table, weights)},
                                  "pool_report": {} if report is None else report})


def _rewritten(dirty, composed):
    return (composed.astype(str).to_numpy() != dirty.astype(str).to_numpy()).any(axis=1)


def test_switch_defaults_to_off_and_keeps_the_union_family():
    assert CARVEPrepConfig().external_repair_capped is False
    dirty = _dirty()
    spectrum = _spectrum(dirty, (0.1, 0.3))
    sel = np.ones(len(dirty)); sel[-12:] = 0.0
    spectrum.update({"rho_loss@0.3": (dirty, sel), "influence@0.3": (dirty, sel.copy())})
    cfg = _cfg(_external(dirty), pool="union", capped=False, fractions=(0.1, 0.3))
    names = set(external_repair_candidates(spectrum, dirty, META, cfg, np.arange(len(dirty)) * 1.0))
    assert names == {"carveprep_ext_jellyfish@0.1", "carveprep_ext_jellyfish@0.3", "carveprep_extb_jellyfish@0.1",
                     "carveprep_extb_jellyfish@0.3", "rho_loss_ext_jellyfish@0.3", "influence_ext_jellyfish@0.3"}


def test_family_is_extc_below_the_largest_fraction():
    dirty = _dirty()
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(_external(dirty)), np.zeros(len(dirty)))
    assert set(out) == {f"carveprep_extc_{SOURCE}@{f}" for f in FRACTIONS[:-1]}


@pytest.mark.parametrize("n", [40, 41, 294, 420, 900])
def test_total_stays_within_the_cap_and_repairs_are_positive(n):
    dirty = _dirty(n)
    report: dict = {}
    score = np.random.default_rng(1).random(n)
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(_external(dirty), report=report), score)
    cap = int(np.ceil(0.3 * n))
    for fraction in FRACTIONS[:-1]:
        name = f"carveprep_extc_{SOURCE}@{fraction}"
        composed, weights = out[name]
        n_deleted = int((weights == 0.0).sum())
        n_repaired = int((_rewritten(dirty, composed) & (weights > 0.0)).sum())
        assert n_deleted == int(np.ceil(fraction * n))
        assert n_repaired > 0
        assert n_deleted + n_repaired <= cap
        assert intervened_records(dirty, composed, weights) == n_deleted + n_repaired == cap
        assert report["external"]["candidates"][name] == {"deleted": n_deleted, "repaired": n_repaired,
                                                          "intervened": cap, "budget": cap}
    assert report["n_candidates"] == len(_spectrum(dirty)) + len(out)


def test_repairs_follow_changed_cells_then_score_then_position():
    dirty = _dirty(40)
    score = np.arange(40) * 1.0
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(_external(dirty, step=3)), score)
    composed, weights = out[f"carveprep_extc_{SOURCE}@0.1"]
    assert set(np.flatnonzero(weights == 0.0)) == {0, 1, 2, 3}
    # Four deletions leave room for eight repairs, ordered by cell count and score.
    assert set(np.flatnonzero(_rewritten(dirty, composed))) == {36, 30, 24, 18, 12, 6, 39, 33}


def test_repairs_stop_at_the_records_the_table_changed():
    dirty = _dirty(40)
    table = dirty.copy()
    for i in (0, 20, 30, 35):
        table.iat[i, 2] = f"fixed{i}"
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table), np.zeros(40))
    composed, weights = out[f"carveprep_extc_{SOURCE}@0.05"]
    # Exclude the deleted record from the three available repairs.
    assert set(np.flatnonzero(_rewritten(dirty, composed))) == {20, 30, 35}
    assert intervened_records(dirty, composed, weights) == 2 + 3


def test_deleted_records_stay_dirty_labels_stay_and_downweights_are_dropped():
    dirty = _dirty(40)
    table = _external(dirty)
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table), np.zeros(40))
    composed, weights = out[f"carveprep_extc_{SOURCE}@0.25"]
    assert np.array_equal(np.unique(weights), [0.0, 1.0])
    assert (composed[weights == 0.0].astype(str).to_numpy() == dirty[weights == 0.0].astype(str).to_numpy()).all()
    assert composed["label"].equals(dirty["label"])
    # Ten deletions leave room for two external repairs.
    rewritten = np.flatnonzero(_rewritten(dirty, composed))
    assert rewritten.size == 2
    assert (composed.iloc[rewritten].astype(str).to_numpy() == table.iloc[rewritten].astype(str).to_numpy()).all()


def test_record_deleted_by_the_source_offers_no_repair():
    dirty = _dirty(40)
    table = _external(dirty)
    source_weights = np.ones(40)
    source_weights[np.arange(0, 40) >= 12] = 0.0
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table, source_weights),
                                     np.arange(40) * 1.0)
    composed, weights = out[f"carveprep_extc_{SOURCE}@0.05"]
    assert set(np.flatnonzero(_rewritten(dirty, composed))) == set(range(2, 12))
    assert weights[12:].min() == 1.0


def test_cap_violation_wrong_pool_missing_table_and_misalignment_raise():
    dirty = _dirty(40)
    table = _external(dirty)
    over = _spectrum(dirty)
    over["carveprep@0.1"] = (dirty, np.where(np.arange(40) < 20, 0.0, 1.0))
    with pytest.raises(ValueError):
        external_repair_candidates(over, dirty, META, _cfg(table), np.zeros(40))
    with pytest.raises(AssertionError):
        external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table, pool="union"), np.zeros(40))
    cfg = CARVEPrepConfig(candidate_pool="within_budget", cleaning_fractions=FRACTIONS,
                          external_repair_sources="raha_baran", external_repair_capped=True)
    with pytest.raises(ValueError):
        external_repair_candidates(_spectrum(dirty), dirty, META, cfg, np.zeros(40))
    with pytest.raises(ValueError):
        external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table.iloc[:-1]), np.zeros(40))
    relabeled = table.copy()
    relabeled.iat[7, 3] = "p" if relabeled.iat[7, 3] == "q" else "q"
    with pytest.raises(ValueError):
        external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(relabeled), np.zeros(40))


def _evidence(dirty):
    """Mark all labels as contradicted so deletion fills the budget."""
    n, d = dirty.shape
    return EvidenceMatrices(prior_score=np.ones((n, d)), structural_evidence=np.zeros((n, d)),
                            tier=np.ones((n, d)), error_type=np.full((n, d), int(ErrorType.NONE)),
                            candidate=np.full((n, d), None, dtype=object), gate_passed=np.zeros((n, d), dtype=bool),
                            label_contradicted=np.ones(n, dtype=bool))


def test_spectrum_keeps_every_member_within_the_cap_and_drops_over_budget_tables():
    n = 100
    dirty = _dirty(n)
    table = _external(dirty)                         # Changing every record exceeds the budget.
    report: dict = {}
    light = dirty.copy()
    light.iat[99, 2] = "fixed"                       # Changing one record stays within the budget.
    cfg = CARVEPrepConfig(candidate_pool="within_budget", cleaning_fractions=FRACTIONS, action_rule="evidence",
                          external_repair_sources=SOURCE, external_repair_capped=True,
                          extra={"external_repair_tables": {SOURCE: (table, None)}, "pool_report": report,
                                 "extra_candidates": {f"bl_{SOURCE}": (table, None), "bl_light": (light, None)}})
    score = np.linspace(1.0, 0.0, n)
    out = _anchor_spectrum({"nofix": (dirty, None)}, dirty, [], cfg, _evidence(dirty), score, META, None)
    cap = int(np.ceil(0.3 * n))
    assert f"bl_{SOURCE}" not in out and report["dropped"][f"bl_{SOURCE}"] == n and "bl_light" in out
    assert {f"carveprep_extc_{SOURCE}@{f}" for f in FRACTIONS[:-1]} <= set(out)
    assert not any("_extb_" in name or "_ext_" in name for name in out)
    for name, (candidate, weights) in out.items():
        assert intervened_records(dirty, candidate, weights) <= cap, name
    for fraction in FRACTIONS[:-1]:
        composed, weights = out[f"carveprep_extc_{SOURCE}@{fraction}"]
        base_weights = out[f"carveprep@{fraction}"][1]
        assert np.array_equal(weights == 0.0, base_weights == 0.0)
        assert int((weights == 0.0).sum()) == int(np.ceil(fraction * n))
        assert int((_rewritten(dirty, composed) & (weights > 0.0)).sum()) == cap - int((weights == 0.0).sum()) > 0
    assert report["n_candidates"] == len(out)


def test_assembly_reads_the_deletions_and_repairs_of_an_adopted_candidate():
    n = 100
    dirty = _dirty(n)
    table = _external(dirty)
    report: dict = {}
    cfg = _cfg(table, report=report)
    pooled = apply_candidate_pool(_spectrum(dirty), dirty, META, cfg, None, None)
    out = external_repair_candidates(pooled, dirty, META, cfg, np.zeros(n))
    name = f"carveprep_extc_{SOURCE}@0.1"
    assert report["budget"] == 30 and report["external"]["candidates"][name]["intervened"] == 30
    result = assemble_allocation(name, {**pooled, **out}, dirty, [], _evidence(dirty), np.zeros(n), cfg, {})
    assert result.chosen_policy == name
    assert int((result.action == int(Action.DELETE)).sum()) == 10
    assert int((result.action == int(Action.REPAIR)).sum()) == 20
    assert int((result.action == int(Action.DOWNWEIGHT)).sum()) == 0
