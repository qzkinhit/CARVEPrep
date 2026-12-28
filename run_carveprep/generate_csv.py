"""Aggregate numeric results across seeds for each experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

VALUE_COLUMNS = ("test_acc", "test_nll", "accuracy", "final_test_acc", "mis_rewrite_rate",
                 "wall_seconds", "n_rows", "n_repaired", "n_deleted", "n_downweighted", "n_acted",
                 "cells_changed", "recall", "recall_at_budget", "ref_acc", "slice_loss")
KEY_CANDIDATES = ("dataset", "consumer", "error_type", "rho", "method", "strategy", "arm", "variant",
                  "regime", "stage", "sample", "adoption_rule", "round", "fd", "lhs", "rhs")


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Group over seeds, reporting mean and std of every value column present."""
    keys = [c for c in KEY_CANDIDATES if c in frame.columns]
    values = [c for c in VALUE_COLUMNS if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]
    assert keys and values, f"nothing to aggregate: keys={keys} values={values}"
    usable = frame[frame["status"].isin(["ok", "degenerate"])] if "status" in frame else frame
    grouped = usable.groupby(keys, dropna=False)[values].agg(["mean", "std", "count"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def main() -> int:
    """Summarize driver result tables under ``--raw`` into ``--out``."""
    parser = argparse.ArgumentParser(description="Aggregate driver output over seeds.")
    parser.add_argument("--raw", required=True, help="directory holding the drivers' raw csv files")
    parser.add_argument("--out", required=True, help="directory the summaries are written to")
    args = parser.parse_args()
    raw, out = Path(args.raw).resolve(), Path(args.out).resolve()
    if raw == out:
        parser.error("--out must differ from --raw")
    out.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(p for p in raw.rglob("*.csv")
                       if not p.is_relative_to(out) and "artifacts" not in p.relative_to(raw).parts
                       and not p.name.endswith("_summary.csv"))
    written = 0
    for path in raw_files:
        columns = pd.read_csv(path, nrows=0).columns
        if not {"dataset", "seed", "status"}.issubset(columns) or not set(VALUE_COLUMNS) & set(columns):
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            print(f"{path.name}: empty, skipped")
            continue
        if "status" in frame.columns:
            counts = frame["status"].value_counts().to_dict()
            print(f"{path.name}: {len(frame)} rows {counts}")
        target = out / path.relative_to(raw).with_name(f"{path.stem}_summary.csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        summarize(frame).to_csv(target, index=False)
        written += 1
        print(f"  wrote {target}")
    if not written:
        parser.error(f"no nonempty driver result tables under {raw}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
