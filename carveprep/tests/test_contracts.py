"""Test dataset alignment, dependencies, label handling and subsampling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carveprep.training.finetune_data import MAX_CLASSES
from carveprep.utils.contracts import DatasetBlob
from tools.dataset_io import OTHER_CLASS, error_mask, load_dataset
from tools.datasets_config import (ALL_DATASETS, DATASETS_CONFIG, TABULAR_DATASETS, TIMESERIES_DATASETS,
                                   get_config)

RELEASED_TIMESERIES = ["tep"]
CAP = 400


def test_registry_covers_the_two_dataset_families() -> None:
    assert len(TABULAR_DATASETS) == 7, TABULAR_DATASETS
    assert set(TIMESERIES_DATASETS) == set(RELEASED_TIMESERIES)
    assert set(ALL_DATASETS) == set(TABULAR_DATASETS) | set(TIMESERIES_DATASETS)
    assert len(TABULAR_DATASETS) + len(RELEASED_TIMESERIES) == 8


@pytest.mark.parametrize("name", TABULAR_DATASETS)
def test_tabular_blob_is_row_aligned(name: str) -> None:
    blob = load_dataset(name, max_rows=CAP, seed=0)
    assert isinstance(blob, DatasetBlob) and blob.name == name
    assert blob.clean is not None, f"{name} is a released clean/dirty pair"
    assert blob.clean.shape == blob.dirty.shape, f"{name}: {blob.clean.shape} vs {blob.dirty.shape}"
    assert list(blob.clean.columns) == list(blob.dirty.columns)
    assert len(blob.dirty) > 0 and len(blob.dirty) <= CAP
    assert blob.task_type in ("classification", "regression")
    assert blob.label_column in blob.dirty.columns
    assert blob.label_column not in blob.feature_columns
    assert set(blob.feature_columns) <= set(blob.dirty.columns)
    mask = error_mask(blob)
    assert mask.shape == blob.dirty.shape and mask.dtype == bool


@pytest.mark.parametrize("name", TABULAR_DATASETS)
def test_tabular_fds_name_real_columns(name: str) -> None:
    blob = load_dataset(name, max_rows=CAP, seed=0)
    for lhs, rhs in blob.fds:
        assert lhs in blob.dirty.columns and rhs in blob.dirty.columns, f"{name}: {lhs}->{rhs}"
        assert lhs != rhs, f"{name}: degenerate FD {lhs}->{rhs}"


def test_fd_rich_datasets_carry_their_dependencies() -> None:
    counts = {n: len(load_dataset(n, max_rows=CAP, seed=0).fds) for n in ("hospitals", "tax", "adult")}
    assert counts["hospitals"] >= 5, counts
    assert counts["tax"] >= 3, counts
    assert counts["adult"] >= 1, counts


@pytest.mark.parametrize("name", RELEASED_TIMESERIES)
def test_timeseries_blob_has_no_ground_truth(name: str) -> None:
    blob = load_dataset(name, max_rows=CAP, seed=0)
    assert blob.clean is None, f"{name} must not invent a clean table"
    assert blob.is_timeseries is True
    assert blob.label_column in blob.dirty.columns
    assert len(blob.dirty) > 0
    with pytest.raises(AssertionError):
        error_mask(blob)


def test_timeseries_cap_keeps_the_sequence_contiguous() -> None:
    full = load_dataset("tep")
    capped = load_dataset("tep", max_rows=50, seed=0)
    assert len(capped.dirty) == 50
    pd.testing.assert_frame_equal(capped.dirty, full.dirty.iloc[:50].reset_index(drop=True))


def test_tabular_cap_is_seed_deterministic() -> None:
    a = load_dataset("hospitals", max_rows=100, seed=0)
    b = load_dataset("hospitals", max_rows=100, seed=0)
    c = load_dataset("hospitals", max_rows=100, seed=7)
    pd.testing.assert_frame_equal(a.dirty, b.dirty)
    assert not a.dirty.equals(c.dirty)


def test_unknown_dataset_fails_loudly() -> None:
    with pytest.raises(KeyError):
        get_config("not_a_dataset")
    with pytest.raises(KeyError):
        load_dataset("not_a_dataset")


@pytest.mark.parametrize("name", TABULAR_DATASETS)
def test_classification_labels_fit_the_consumer(name: str) -> None:
    blob = load_dataset(name)
    if blob.task_type != "classification":
        return
    assert blob.clean[blob.label_column].astype(str).nunique() <= MAX_CLASSES
    assert blob.dirty[blob.label_column].astype(str).nunique() <= MAX_CLASSES


def _write_fifteen_class_dataset(root: Path) -> tuple[list[str], str]:
    """Write paired tables with fifteen label values of different frequencies."""
    folder = root / "synthetic15"
    folder.mkdir(parents=True)
    labels, features = [], []
    for k in range(15):
        labels += [f"c{k:02d}"] * (2 * (15 - k))
        features += list(range(2 * (15 - k)))
    clean = pd.DataFrame({"index": np.arange(len(labels)), "feature": features, "label": labels})
    dirty = clean.copy()
    dirty.loc[0, "label"] = "c01"          # an error inside the kept values
    dirty.loc[1, "label"] = "c14"          # an error that lands in the bucket
    clean.to_csv(folder / "clean_index.csv", index=False)
    dirty.to_csv(folder / "dirty_index.csv", index=False)
    (folder / "rules.txt").write_text("[FD]\n")
    return [f"c{k:02d}" for k in range(9)], "label"


def test_high_cardinality_label_is_bucketed_at_load(tmp_path: Path, monkeypatch) -> None:
    expected_kept, label = _write_fifteen_class_dataset(tmp_path)
    monkeypatch.setitem(DATASETS_CONFIG, "synthetic15", {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": label, "task_type": "classification", "index_column": "index",
        "exclude_columns": [], "feature_columns": "auto", "rules_file": "rules.txt",
        "description": "Synthetic fifteen-class label for the bucketing test.",
    })
    blob = load_dataset("synthetic15", data_root=tmp_path)

    assert blob.config["label_bucketed"] is True
    assert blob.config["label_classes_kept"] == expected_kept
    assert set(blob.clean[label]) == set(expected_kept) | {OTHER_CLASS}
    assert blob.clean[label].nunique() == MAX_CLASSES
    assert blob.dirty[label].nunique() == MAX_CLASSES
    # The six least frequent classes contain 42 records.
    assert int((blob.clean[label] == OTHER_CLASS).sum()) == 42
    assert blob.dirty.loc[0, label] == "c01", "an error inside the kept values keeps its own name"
    assert blob.dirty.loc[1, label] == OTHER_CLASS, "an error outside the kept values joins the bucket"
    assert int(error_mask(blob).sum()) == 2


def test_low_cardinality_label_is_left_alone() -> None:
    blob = load_dataset("hospitals", max_rows=CAP, seed=0)
    assert blob.config["label_bucketed"] is False
    assert blob.config["label_classes_kept"] == []


def test_error_mask_marks_only_differing_cells() -> None:
    blob = load_dataset("hospitals", max_rows=200, seed=0)
    mask = error_mask(blob)
    same = blob.clean.astype(str).to_numpy() == blob.dirty.astype(str).to_numpy()
    assert np.array_equal(mask, ~same)
    assert 0 < int(mask.sum()) < mask.size


def _write_sentinel_label_dataset(root: Path) -> str:
    """Write paired tables with missing values in the clean label column."""
    folder = root / "sentinel_label"
    folder.mkdir(parents=True)
    labels = ["empty"] * 6 + ["a"] * 4 + ["b"] * 3 + ["?"] * 2
    clean = pd.DataFrame({"index": np.arange(len(labels)), "marker": np.arange(len(labels)),
                          "label": labels})
    dirty = clean.copy()
    dirty.loc[6, "label"] = "b"            # Introduce a label error on a retained row.
    clean.to_csv(folder / "clean_index.csv", index=False)
    dirty.to_csv(folder / "dirty_index.csv", index=False)
    (folder / "rules.txt").write_text("[FD]\n")
    return "label"


def test_a_sentinel_label_drops_the_record_at_load(tmp_path: Path, monkeypatch) -> None:
    label = _write_sentinel_label_dataset(tmp_path)
    monkeypatch.setitem(DATASETS_CONFIG, "sentinel_label", {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": label, "task_type": "classification", "index_column": "index",
        "exclude_columns": [], "feature_columns": "auto", "rules_file": "rules.txt",
        "description": "Synthetic sentinel-valued label for the drop test.",
    })
    blob = load_dataset("sentinel_label", data_root=tmp_path)

    assert blob.config["label_sentinel_rows_dropped"] == 8
    assert len(blob.clean) == 7 and len(blob.dirty) == 7
    assert list(blob.clean["marker"]) == list(range(6, 13))
    assert list(blob.dirty["marker"]) == list(blob.clean["marker"]), "the pair stays row aligned"
    assert set(blob.clean[label].astype(str)) == {"a", "b"}
    assert blob.dirty.loc[0, label] == "b", "a released label error on a surviving record survives"
    assert int(error_mask(blob).sum()) == 1


def test_a_label_without_sentinels_loses_no_record() -> None:
    blob = load_dataset("hospitals", max_rows=CAP, seed=0)
    assert blob.config["label_sentinel_rows_dropped"] == 0
