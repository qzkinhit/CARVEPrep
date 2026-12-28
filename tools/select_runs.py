"""Select the highest reference accuracy per run key and break ties by training seed."""
from __future__ import annotations

import argparse
import math

import pandas as pd

DEFAULT_KEYS = ("dataset", "consumer", "error_type", "rho", "seed", "method", "tag")


def select(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per key group: the run with the highest reference accuracy, smallest training seed on ties."""
    keys = [k for k in keys if k in frame.columns]
    frame = frame.copy()
    frame["ref_acc"] = pd.to_numeric(frame.get("ref_acc"), errors="coerce")
    frame["test_acc"] = pd.to_numeric(frame.get("test_acc"), errors="coerce")
    frame["train_seed"] = pd.to_numeric(frame.get("train_seed"), errors="coerce").fillna(-1)
    ok = frame[frame["status"].isin(["ok", "degenerate"])] if "status" in frame.columns else frame
    rows = []
    for _, group in ok.groupby(keys, dropna=False, sort=False):
        ranked = group.sort_values(["ref_acc", "train_seed"], ascending=[False, True], na_position="last")
        best = ranked.iloc[0].copy()
        best["n_runs"] = int(len(group))
        best["test_acc_min"] = float(group["test_acc"].min())
        best["test_acc_max"] = float(group["test_acc"].max())
        best["test_acc_mean"] = float(group["test_acc"].mean())
        best["ref_acc_selected"] = best["ref_acc"] if not (isinstance(best["ref_acc"], float) and math.isnan(best["ref_acc"])) else ""
        rows.append(best)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("raw", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--keys", default=",".join(DEFAULT_KEYS))
    args = parser.parse_args()
    frames = [pd.read_csv(path, dtype=str, keep_default_na=False) for path in args.raw]
    frame = pd.concat(frames, ignore_index=True)
    selected = select(frame, args.keys.split(","))
    selected.to_csv(args.out, index=False)
    print(f"{len(frame)} runs -> {len(selected)} selected cells -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
