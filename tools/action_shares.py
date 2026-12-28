"""Compare action frequencies and accuracy across action menus and error rates."""
from __future__ import annotations

import argparse

import pandas as pd


def shares(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[(frame["method"] == "carveprep") & frame["status"].isin(["ok", "degenerate"])].copy()
    for column in ("test_acc", "n_rows", "n_repaired", "n_deleted", "n_downweighted", "n_repair_downweighted"):
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    frame["share_repair"] = frame["n_repaired"] / frame["n_rows"]
    frame["share_delete"] = frame["n_deleted"] / frame["n_rows"]
    frame["share_downweight"] = frame["n_downweighted"] / frame["n_rows"]
    grouped = frame.groupby(["error_type", "rho", "tag"]).agg(
        tables=("dataset", "nunique"), test_acc=("test_acc", "mean"),
        share_repair=("share_repair", "mean"), share_delete=("share_delete", "mean"),
        share_downweight=("share_downweight", "mean")).reset_index()
    full = grouped[grouped["tag"] == "full"].set_index(["error_type", "rho"])["test_acc"]
    grouped["delta_vs_full"] = [
        row.test_acc - full.get((row.error_type, row.rho), float("nan")) for row in grouped.itertuples()]
    return grouped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("selected")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    table = shares(pd.read_csv(args.selected, dtype=str, keep_default_na=False))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if args.out:
        table.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
