"""Load registered tables and time series with their features, labels and constraints."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carveprep.training.finetune_data import MAX_CLASSES
from carveprep.utils.contracts import DatasetBlob
from carveprep.utils.encoding import MISSING_TOKENS
from carveprep.utils.logger import get_logger
from tools import tep_loader
from tools.datasets_config import DATA_ROOT, FALLBACK_FDS, get_config
from tools.rules_parser import parse_rules

_LOG = get_logger(__name__)

OTHER_CLASS = "other"        # the bucket every value outside the kept classes is mapped to


def _load_timeseries(base: str, record: str, cfg: dict, data_root: Path) -> DatasetBlob:
    """Load a named time series with its registered loader."""
    loader = cfg["loader"]
    if loader == "tep":
        return tep_loader.make_anomaly_task(record, data_root)
    raise KeyError(f"dataset {base!r} declares unknown loader {loader!r}")


def _subsample(blob: DatasetBlob, max_rows: int, seed: int) -> DatasetBlob:
    """Cap the number of records: a random subset for tables, a prefix for sequences."""
    n = len(blob.dirty)
    if n <= max_rows:
        return blob
    if blob.is_timeseries:
        keep = np.arange(max_rows)          # Preserve the order of the sequence.
    else:
        keep = np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))
    clean = None if blob.clean is None else blob.clean.iloc[keep].reset_index(drop=True)
    return DatasetBlob(name=blob.name, dirty=blob.dirty.iloc[keep].reset_index(drop=True), clean=clean,
                       fds=blob.fds, label_column=blob.label_column, task_type=blob.task_type,
                       feature_columns=blob.feature_columns, domain=blob.domain, config=blob.config)


def _drop_sentinel_labels(name: str, clean: pd.DataFrame, dirty: pd.DataFrame,
                          label: str) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Remove rows with missing clean labels from both aligned tables."""
    values = clean[label].astype(str).str.strip().str.lower()
    sentinel = values.isin(MISSING_TOKENS).to_numpy()
    n_dropped = int(sentinel.sum())
    if n_dropped == 0:
        return clean, dirty, 0
    keep = ~sentinel
    _LOG.info("%s: dropped %d of %d records whose clean label %r is a sentinel missing token",
              name, n_dropped, len(clean), label)
    return clean[keep].reset_index(drop=True), dirty[keep].reset_index(drop=True), n_dropped


def _bucket_label(name: str, clean: pd.DataFrame, dirty: pd.DataFrame,
                  label: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Map infrequent classes to a common label in both tables when the class limit is exceeded."""
    counts = clean[label].astype(str).value_counts()
    if len(counts) <= MAX_CLASSES:
        return clean, dirty, []
    order = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
    kept = [str(value) for value, _ in order[:MAX_CLASSES - 1]]
    keep_set = set(kept)
    clean, dirty = clean.copy(), dirty.copy()
    for frame in (clean, dirty):
        values = frame[label].astype(str)
        frame[label] = values.where(values.isin(keep_set), OTHER_CLASS)
    _LOG.info("%s: label %r bucketed from %d values to %d, kept %s plus %r",
              name, label, len(counts), MAX_CLASSES, kept, OTHER_CLASS)
    return clean, dirty, kept


def load_dataset(name: str, max_rows: int | None = None, seed: int = 0,
                 data_root: str | Path | None = None) -> DatasetBlob:
    """Load a registered dataset with an optional row limit."""
    root = Path(data_root) if data_root is not None else DATA_ROOT
    base, _, record = name.partition("/")
    cfg = get_config(base)

    if "loader" in cfg:
        blob = _load_timeseries(base, record or cfg["default_record"], cfg, root)
        return blob if max_rows is None else _subsample(blob, max_rows, seed)
    assert not record, f"dataset {base!r} has no records; got {name!r}"

    folder = root / base
    clean = pd.read_csv(folder / cfg["clean_file"], low_memory=False)
    dirty = pd.read_csv(folder / cfg["dirty_file"], low_memory=False)

    index_column = cfg["index_column"]
    if index_column in clean.columns and index_column in dirty.columns:
        clean, dirty = clean.set_index(index_column), dirty.set_index(index_column)
        shared = clean.index.intersection(dirty.index)
        clean, dirty = clean.loc[shared], dirty.loc[shared]
    clean, dirty = clean.reset_index(drop=True), dirty.reset_index(drop=True)

    columns = [c for c in dirty.columns if c in clean.columns and c not in cfg["exclude_columns"]]
    clean, dirty = clean[columns], dirty[columns]

    label = cfg["label_column"]
    assert label in columns, f"label {label!r} missing from {base} columns {columns}"
    features = ([c for c in columns if c != label] if cfg["feature_columns"] == "auto"
                else [c for c in cfg["feature_columns"] if c in columns])

    clean, dirty, n_sentinel_rows = _drop_sentinel_labels(base, clean, dirty, label)
    kept_classes: list[str] = []
    if cfg["task_type"] == "classification":
        clean, dirty, kept_classes = _bucket_label(base, clean, dirty, label)

    rules = parse_rules(folder / cfg["rules_file"])
    fds = rules["fds"] or FALLBACK_FDS.get(base, [])
    fds = [(lhs, rhs) for lhs, rhs in fds if lhs in columns and rhs in columns]

    config = {"is_timeseries": bool(cfg.get("is_timeseries", False)), "has_clean": True,
              "description": cfg["description"], "label_bucketed": bool(kept_classes),
              "label_classes_kept": kept_classes,
              "label_sentinel_rows_dropped": int(n_sentinel_rows)}
    blob = DatasetBlob(name=base, dirty=dirty, clean=clean, fds=fds, label_column=label,
                       task_type=cfg["task_type"], feature_columns=features,
                       domain=rules["domain"], config=config)
    return blob if max_rows is None else _subsample(blob, max_rows, seed)


def error_mask(blob: DatasetBlob) -> np.ndarray:
    """Mark cells where the dirty and clean values differ."""
    assert blob.clean is not None, f"{blob.name} has no paired clean table for a ground-truth mask"
    return blob.clean.astype(str).to_numpy() != blob.dirty.astype(str).to_numpy()
