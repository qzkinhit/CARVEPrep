"""Test how external repairs combine with record selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import CARVEPrepConfig
from carveprep.core.adoption.adopt import matched_shortlist, topk_candidates
from carveprep.core.adoption.candidate_policies import (PolicyMeta, compose_external, external_budgeted_sets,
                                                       external_changes, external_repair_candidates, external_sources,
                                                       intervened_records)

META = PolicyMeta("label", "classification", None, False)


def _dirty(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": [f"a{i}" for i in range(n)], "b": [f"b{i % 7}" for i in range(n)],
                         "c": rng.integers(0, 50, n).astype(str), "label": rng.choice(["p", "q"], n)}, dtype=object)


def _external(dirty):
    """Rewrites column a on every third record and columns a and b on every sixth record."""
    table = dirty.copy()
    for i in range(0, len(dirty), 3):
        table.iat[i, 0] = f"fixed{i}"
    for i in range(0, len(dirty), 6):
        table.iat[i, 1] = f"fixed{i}"
    return table


def _cfg(fractions=(0.1, 0.3), sources="jellyfish", table=None, weights=None, report=None):
    return CARVEPrepConfig(candidate_pool="union", cleaning_fractions=fractions, external_repair_sources=sources,
                           extra={"external_repair_tables": {"jellyfish": (table, weights)},
                                  "pool_report": {} if report is None else report})


def _spectrum(dirty):
    w1 = np.ones(len(dirty)); w1[:2] = 0.0; w1[2:4] = 0.5
    w3 = np.ones(len(dirty)); w3[:5] = 0.0; w3[5] = 0.5
    sel = np.ones(len(dirty)); sel[-12:] = 0.0
    return {"nofix": (dirty, None), "carveprep@0.1": (dirty, w1), "carveprep@0.3": (dirty, w3),
            "rho_loss@0.3": (dirty, sel), "influence@0.3": (dirty, sel.copy())}


def test_default_config_is_empty():
    assert CARVEPrepConfig().external_repair_sources == ""
    assert external_sources("") == ()
    assert external_sources("jellyfish+raha_baran") == ("jellyfish", "raha_baran")


def test_changed_cells_skip_label_and_deleted_source_records():
    dirty = _dirty()
    table = _external(dirty)
    weights = np.ones(len(dirty)); weights[0] = 0.0
    changed, report = external_changes(dirty, table, weights, "label")
    assert not changed[0].any() and changed[3, 0] and changed[6, 1]
    assert not changed[:, list(dirty.columns).index("label")].any()
    assert report["records_deleted_by_source"] == 1


@pytest.mark.parametrize("break_table", ["short", "columns", "label", "shuffled"])
def test_misaligned_table_raises(break_table):
    dirty = _dirty(400)
    table = _external(dirty)
    if break_table == "short":
        table = table.iloc[:-1]
    elif break_table == "columns":
        table = table.rename(columns={"a": "z"})
    elif break_table == "label":
        table.iat[5, 3] = "p" if table.iat[5, 3] == "q" else "q"
    else:
        # Permute within classes to change the row order while preserving the labels.
        labels = dirty["label"].to_numpy()
        order = np.arange(len(dirty))
        for value in ("p", "q"):
            members = np.flatnonzero(labels == value)
            order[members] = np.roll(members, 1)
        table = table.iloc[order].reset_index(drop=True)
    with pytest.raises(ValueError):
        external_changes(dirty, table, None, "label")


def test_composition_takes_deletions_and_external_values_only():
    dirty = _dirty()
    table = _external(dirty)
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table=table), np.arange(len(dirty)) * 1.0)
    composed, weights = out["carveprep_ext_jellyfish@0.3"]
    assert set(np.flatnonzero(weights == 0.0)) == set(range(5))
    assert np.array_equal(np.unique(weights), [0.0, 1.0])            # Reset the previous weight.
    assert (composed.iloc[:5].astype(str).to_numpy() == dirty.iloc[:5].astype(str).to_numpy()).all()
    assert (composed.iloc[5:].astype(str).to_numpy() == table.iloc[5:].astype(str).to_numpy()).all()
    assert composed["label"].equals(dirty["label"])
    selection, sel_weights = out["rho_loss_ext_jellyfish@0.3"]
    assert sel_weights.sum() == len(dirty) - 12
    assert (selection.iloc[:-12].astype(str).to_numpy() == table.iloc[:-12].astype(str).to_numpy()).all()
    assert (selection.iloc[-12:].astype(str).to_numpy() == dirty.iloc[-12:].astype(str).to_numpy()).all()
    assert {"carveprep_ext_jellyfish@0.1", "carveprep_extb_jellyfish@0.1", "carveprep_extb_jellyfish@0.3",
            "influence_ext_jellyfish@0.3"} <= set(out)


def test_budgeted_candidate_holds_the_cap_and_the_order():
    dirty = _dirty()
    table = _external(dirty)
    score = np.arange(len(dirty)) * 1.0
    report: dict = {}
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table=table, report=report), score)
    for fraction, name in ((0.1, "carveprep_extb_jellyfish@0.1"), (0.3, "carveprep_extb_jellyfish@0.3")):
        composed, weights = out[name]
        assert intervened_records(dirty, composed, weights) <= int(np.ceil(fraction * len(dirty)))
    composed, weights = out["carveprep_extb_jellyfish@0.3"]
    budget = 12
    repaired = set(np.flatnonzero((composed.astype(str).to_numpy() != dirty.astype(str).to_numpy()).any(axis=1)))
    assert set(np.flatnonzero(weights == 0.0)) == set(range(5)) and len(repaired) == budget - 5
    # Prioritize the number of rewritten cells and then the record score.
    assert repaired == {36, 30, 24, 18, 12, 6, 39}
    assert report["external"]["candidates"]["carveprep_extb_jellyfish@0.3"]["intervened"] == budget
    assert report["n_candidates"] == 5 + len(out)


def test_budget_cuts_deletions_by_lowest_score_first():
    deleted = np.zeros(10, dtype=bool); deleted[:6] = True
    kept, repair = external_budgeted_sets(deleted, np.ones((10, 2), dtype=bool), np.arange(10) * 1.0, 0.3)
    assert set(np.flatnonzero(kept)) == {3, 4, 5} and not repair.any()


def test_deleted_source_record_stays_dirty():
    dirty = _dirty()
    table = _external(dirty)
    weights = np.ones(len(dirty)); weights[9] = 0.0
    out = external_repair_candidates(_spectrum(dirty), dirty, META, _cfg(table=table, weights=weights),
                                     np.zeros(len(dirty)))
    composed, composed_weights = out["carveprep_ext_jellyfish@0.3"]
    assert composed.iat[9, 0] == dirty.iat[9, 0] and composed_weights[9] == 1.0


def test_missing_table_and_wrong_pool_raise():
    dirty = _dirty()
    cfg = CARVEPrepConfig(candidate_pool="union", cleaning_fractions=(0.3,), external_repair_sources="raha_baran")
    with pytest.raises(ValueError):
        external_repair_candidates(_spectrum(dirty), dirty, META, cfg, np.zeros(len(dirty)))
    cfg = CARVEPrepConfig(candidate_pool="main", cleaning_fractions=(0.3,), external_repair_sources="raha_baran")
    with pytest.raises(AssertionError):
        external_repair_candidates(_spectrum(dirty), dirty, META, cfg, np.zeros(len(dirty)))


def test_composed_candidates_are_not_mandatory():
    names = ["nofix", "carveprep@0.3", "rho_loss@0.3", "influence@0.3", "rho_loss_ext_jellyfish@0.3",
             "influence_ext_jellyfish@0.3", "carveprep_ext_jellyfish@0.3"]
    scores = {n: 0.5 + 0.01 * i for i, n in enumerate(names)}
    scores["rho_loss_ext_jellyfish@0.3"] = 0.1
    scores["influence_ext_jellyfish@0.3"] = 0.1
    assert topk_candidates(scores, 1, names) == ["nofix", "carveprep_ext_jellyfish@0.3", "rho_loss@0.3", "influence@0.3"]
    assert "rho_loss_ext_jellyfish@0.3" not in matched_shortlist(scores, 4, names)
    scores["rho_loss_ext_jellyfish@0.3"] = 0.99
    assert "rho_loss_ext_jellyfish@0.3" in topk_candidates(scores, 1, names)


def test_compose_without_repair_mask_leaves_deleted_records_dirty():
    dirty = _dirty(12)
    table = _external(dirty)
    changed, _ = external_changes(dirty, table, None, "label")
    deleted = np.zeros(12, dtype=bool); deleted[0] = True
    composed, weights = compose_external(dirty, table, changed, deleted)
    assert composed.iat[0, 0] == dirty.iat[0, 0] and composed.iat[3, 0] == table.iat[3, 0] and weights[0] == 0.0
