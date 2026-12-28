"""Test the record selection scores on synthetic pools."""
from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark.Methods.selection import (
    dsir_wrapper, el2n_wrapper, influence_wrapper, rho_loss_wrapper,
)
from carveprep.utils.contracts import DatasetBlob

NO_FDS: list[tuple[str, str]] = []


def make_blob(dirty: pd.DataFrame, label: str, feats: list[str],
              task: str = "classification") -> DatasetBlob:
    """Build a dataset object for selection tests."""
    return DatasetBlob(name="mechanism", dirty=dirty, clean=None, fds=NO_FDS,
                       label_column=label, task_type=task, feature_columns=feats)


def kept(result: dict) -> set[int]:
    """Return the indices of positive-weight records."""
    weight = np.asarray(result["sample_weight"], dtype=float)
    assert set(np.unique(weight)).issubset({0.0, 1.0}), (
        f"selection weights must be binary, got {sorted(set(np.unique(weight)))}")
    return set(int(i) for i in np.flatnonzero(weight > 0))


def delete_fraction(n: int, keep: int) -> float:
    """Return the deletion fraction for the requested number of retained rows."""
    return 1.0 - keep / n


def assert_untouched(result: dict, dirty: pd.DataFrame) -> None:
    """Check that selection preserves the cell values."""
    assert result["repaired"].astype(str).equals(dirty.astype(str)), (
        "a selection baseline must not write a cell value")
    assert not np.asarray(result["flagged"], dtype=bool).any(), (
        "a selection baseline claims no cell is an error")


def _flipped_label_pool(n: int = 60, n_flip: int = 6) -> tuple[pd.DataFrame, pd.DataFrame, set[int]]:
    """Introduce label flips into a separable two-class pool."""
    group = ["A"] * (n // 2) + ["B"] * (n // 2)
    label = ["0" if g == "A" else "1" for g in group]
    flipped = set(range(0, n // 2, (n // 2) // (n_flip // 2)))
    flipped |= {i + n // 2 for i in list(flipped)[: n_flip // 2]}
    flipped = set(sorted(flipped)[:n_flip])
    for i in flipped:
        label[i] = "1" if label[i] == "0" else "0"
    dirty = pd.DataFrame({"grp": group, "aux": [f"c{i % 3}" for i in range(n)], "y": label})
    reference = pd.DataFrame({"grp": ["A"] * 15 + ["B"] * 15,
                              "aux": [f"c{i % 3}" for i in range(30)],
                              "y": ["0"] * 15 + ["1"] * 15})
    return dirty, reference, flipped


def test_el2n_keeps_exactly_the_records_the_probe_gets_wrong() -> None:
    dirty, reference, flipped = _flipped_label_pool()
    blob = make_blob(dirty, "y", ["grp", "aux"])
    result = el2n_wrapper.clean(dirty, NO_FDS, blob, reference_frame=reference,
                                budget_fraction=delete_fraction(len(dirty), len(flipped)), seed=0)
    assert kept(result) == flipped
    assert_untouched(result, dirty)


def test_influence_keeps_the_records_consistent_with_the_reference() -> None:
    n = 60
    group = ["A", "B"] * (n // 2)
    consistent = {i for i in range(n) if i % 4 < 2}
    label = []
    for i, g in enumerate(group):
        agreeing = "0" if g == "A" else "1"
        disagreeing = "1" if g == "A" else "0"
        label.append(agreeing if i in consistent else disagreeing)
    dirty = pd.DataFrame({"grp": group, "aux": [f"c{i % 3}" for i in range(n)], "y": label})
    reference = pd.DataFrame({"grp": ["A", "B"] * 15,
                              "aux": [f"c{i % 3}" for i in range(30)],
                              "y": ["0", "1"] * 15})
    blob = make_blob(dirty, "y", ["grp", "aux"])

    result = influence_wrapper.clean(dirty, NO_FDS, blob, reference_frame=reference,
                                     budget_fraction=delete_fraction(n, len(consistent)), seed=0)
    assert kept(result) == consistent
    assert_untouched(result, dirty)


def test_rho_loss_drops_the_records_the_holdout_model_cannot_learn() -> None:
    per_group = 20
    group = ["A"] * per_group + ["B"] * per_group + ["C"] * per_group
    label = ["0"] * per_group + ["1"] * per_group + ["z"] * per_group
    n = len(group)
    dirty = pd.DataFrame({"grp": group, "aux": [f"c{i % 3}" for i in range(n)], "y": label})
    reference = pd.DataFrame({"grp": ["A"] * 30 + ["B"] * 30,
                              "aux": [f"c{i % 3}" for i in range(60)],
                              "y": ["0"] * 30 + ["1"] * 30})
    blob = make_blob(dirty, "y", ["grp", "aux"])

    learnable = set(range(2 * per_group))
    result = rho_loss_wrapper.clean(dirty, NO_FDS, blob, reference_frame=reference,
                                    budget_fraction=delete_fraction(n, len(learnable)), seed=0)
    assert kept(result) == learnable
    assert_untouched(result, dirty)


def test_dsir_keeps_the_records_whose_tokens_match_the_reference() -> None:
    n_each, n_features = 30, 10
    columns = [f"f{j}" for j in range(n_features)]
    matching = {f"f{j}": [f"r{j}"] * n_each for j in range(n_features)}
    foreign = {f"f{j}": [f"z{j}"] * n_each for j in range(n_features)}
    dirty = pd.concat([pd.DataFrame(matching), pd.DataFrame(foreign)], ignore_index=True)
    dirty["y"] = ["0", "1"] * (len(dirty) // 2)
    reference = pd.DataFrame({f"f{j}": [f"r{j}"] * 20 for j in range(n_features)})
    reference["y"] = ["0", "1"] * 10
    blob = make_blob(dirty, "y", columns)

    result = dsir_wrapper.clean(dirty, NO_FDS, blob, reference_frame=reference,
                                budget_fraction=delete_fraction(len(dirty), n_each), seed=0)
    assert kept(result) == set(range(n_each))
    assert_untouched(result, dirty)
