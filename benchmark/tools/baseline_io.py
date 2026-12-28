"""Load, split and evaluate datasets for the baseline commands."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from carveprep.utils.contracts import DatasetBlob
from carveprep.utils.metrics import (detection_metrics, downstream_metric, paired_rowscores,
                                redr_metric, repair_quality)
from tools.dataset_io import error_mask, load_dataset
from tools.reeval_with_split import SPLIT_SEED, unified_split

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = BENCHMARK_ROOT / "results"
DEFAULT_DATASETS = ("hospitals", "beers", "flights", "tax")
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_BUDGET_FRACTION = 0.6      # record budget f shared by every budgeted baseline

SUMMARY_COLUMNS = [
    "method", "dataset", "seed", "status", "n_train", "n_columns", "budget_fraction",
    "detection_precision", "detection_recall", "detection_f1",
    "correctly_repaired", "wrongly_modified", "cells_changed", "edr", "mis_rewrite_rate",
    "redr", "kept_records", "deleted_records", "downweighted_records",
    "downstream", "downstream_nofix", "downstream_gain", "probe_score",
    "cost_seconds", "note",
]


def subset_blob(blob: DatasetBlob, index: np.ndarray) -> DatasetBlob:
    """A row subset of a blob, keeping every column, FD and task field intact."""
    clean = None if blob.clean is None else blob.clean.iloc[index].reset_index(drop=True)
    return DatasetBlob(name=blob.name, dirty=blob.dirty.iloc[index].reset_index(drop=True),
                       clean=clean, fds=blob.fds, label_column=blob.label_column,
                       task_type=blob.task_type, feature_columns=blob.feature_columns,
                       domain=blob.domain, config=blob.config)


def split_views(blob: DatasetBlob, split_seed: int = SPLIT_SEED
                ) -> tuple[DatasetBlob, pd.DataFrame, pd.DataFrame]:
    """Training-pool blob, reference frame and held-out test frame of one dataset."""
    train_idx, val_idx, test_idx = unified_split(len(blob.dirty), split_seed)
    source = blob.dirty if blob.clean is None else blob.clean
    return (subset_blob(blob, train_idx),
            source.iloc[val_idx].reset_index(drop=True),
            source.iloc[test_idx].reset_index(drop=True))


def _weight_counts(sample_weight: np.ndarray | None, n: int) -> tuple[int, int, int]:
    """Kept / deleted / downweighted record counts of a weight vector."""
    if sample_weight is None:
        return n, 0, 0
    w = np.asarray(sample_weight, dtype=float).reshape(-1)
    return int((w > 0).sum()), int((w <= 0).sum()), int(((w > 0) & (w < 1)).sum())


def evaluate_prepared(train_blob: DatasetBlob, repaired: pd.DataFrame,
                      sample_weight: np.ndarray | None, flagged: np.ndarray,
                      test_frame: pd.DataFrame) -> dict:
    """Detection, repair, REDR and downstream numbers of one prepared training pool."""
    assert len(repaired) == len(train_blob.dirty), (
        f"prepared table has {len(repaired)} records, pool has {len(train_blob.dirty)}")
    out: dict = {"n_train": int(len(train_blob.dirty)), "n_columns": int(train_blob.dirty.shape[1])}
    if train_blob.clean is not None:
        out.update({f"detection_{k}": v for k, v in
                    detection_metrics(error_mask(train_blob), np.asarray(flagged, dtype=bool)).items()})
        out.update(repair_quality(train_blob.clean, train_blob.dirty, repaired))
        out.update(redr_metric(train_blob.clean, train_blob.dirty, repaired, sample_weight))
    kept, deleted, downweighted = _weight_counts(sample_weight, len(train_blob.dirty))
    out.update({"kept_records": kept, "deleted_records": deleted,
                "downweighted_records": downweighted})

    label, task, feats = train_blob.label_column, train_blob.task_type, train_blob.feature_columns
    rows = paired_rowscores(repaired, sample_weight, test_frame, label, task, feats)
    base = paired_rowscores(train_blob.dirty, None, test_frame, label, task, feats)
    out["downstream"] = None if rows is None else float(np.mean(rows))
    out["downstream_nofix"] = None if base is None else float(np.mean(base))
    out["downstream_gain"] = (None if rows is None or base is None
                              else float(np.mean(rows) - np.mean(base)))
    kept_mask = (np.ones(len(repaired), dtype=bool) if sample_weight is None
                 else np.asarray(sample_weight, dtype=float).reshape(-1) > 0)
    probe = downstream_metric(repaired.loc[kept_mask].reset_index(drop=True), label, task, feats,
                              sample_weight=None if sample_weight is None
                              else np.asarray(sample_weight, dtype=float)[kept_mask])
    out["probe_score"], out["probe_std"] = probe["score"], probe["std"]
    out["metric"] = probe["metric"]
    return out


def write_result(method: str, dataset: str, seed: int, record: dict) -> Path:
    """Write the per-run json and append the summary csv row of one baseline run."""
    folder = RESULTS_ROOT / method
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset}_seed{seed}.json"
    path.write_text(json.dumps(record, indent=2, default=str))
    summary = folder / "summary.csv"
    is_new = not summary.exists()
    with summary.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow({key: record.get(key) for key in SUMMARY_COLUMNS})
    return path


def run_one(method: str, clean: Callable, dataset: str, seed: int, max_rows: int | None,
            budget_fraction: float, data_root: str | None, split_seed: int) -> dict:
    """Run one wrapper on one dataset and seed, and return the metric record."""
    blob = load_dataset(dataset, max_rows=max_rows, seed=seed, data_root=data_root)
    train_blob, reference, test = split_views(blob, split_seed)
    started = time.perf_counter()
    result = clean(train_blob.dirty, train_blob.fds, train_blob, reference_frame=reference,
                   budget_fraction=budget_fraction, seed=seed)
    cost = time.perf_counter() - started
    repaired = result["repaired"].reset_index(drop=True)
    record = {"method": method, "dataset": dataset, "seed": seed, "status": "ok",
              "budget_fraction": budget_fraction, "split_seed": split_seed,
              "cost_seconds": round(cost, 3), "note": result.get("note", "")}
    record.update(evaluate_prepared(train_blob, repaired, result.get("sample_weight"),
                                    result["flagged"], test))
    for key, value in result.items():
        if key not in ("repaired", "sample_weight", "flagged", "note"):
            record[key] = value
    return record


def _skipped(method: str, dataset: str, seed: int, reason: str) -> dict:
    """Record the reason a run was skipped."""
    return {"method": method, "dataset": dataset, "seed": seed, "status": "skipped",
            "note": reason, "cost_seconds": 0.0}


def build_parser(method: str) -> argparse.ArgumentParser:
    """The argument surface shared by every baseline runner."""
    parser = argparse.ArgumentParser(description=f"Run the {method} baseline under the unified split.")
    parser.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--max_rows", type=int, default=1000)
    parser.add_argument("--budget_fraction", type=float, default=DEFAULT_BUDGET_FRACTION)
    parser.add_argument("--split_seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--data_root", default=None)
    return parser


def run_cli(method: str, module_path: str, argv: list[str] | None = None) -> int:
    """Run the selected wrapper for each dataset and seed."""
    args = build_parser(method).parse_args(argv)
    try:
        clean = importlib.import_module(module_path).clean
    except ImportError as error:
        for dataset in args.datasets:
            for seed in args.seeds:
                write_result(method, dataset, seed, _skipped(method, dataset, seed, str(error)))
        print(f"[{method}] skipped: {error}", flush=True)
        return 0
    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"[{method}] {dataset} seed={seed}", flush=True)
            record = run_one(method, clean, dataset, seed, args.max_rows,
                             args.budget_fraction, args.data_root, args.split_seed)
            write_result(method, dataset, seed, record)
            print(f"    f1={record.get('detection_f1')} edr={record.get('edr')} "
                  f"redr={record.get('redr')} downstream={record.get('downstream')} "
                  f"{record['cost_seconds']}s", flush=True)
    return 0


def main() -> int:
    """Parse baseline arguments and dispatch the selected method."""
    parser = argparse.ArgumentParser(description="Run any baseline wrapper by module path.")
    parser.add_argument("--method", required=True)
    parser.add_argument("--module", required=True)
    known, rest = parser.parse_known_args()
    return run_cli(known.method, known.module, rest)


if __name__ == "__main__":
    raise SystemExit(main())
