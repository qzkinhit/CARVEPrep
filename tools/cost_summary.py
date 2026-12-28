"""Summarize preparation time, training time and the number of short post-training runs."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

CELL = ["dataset", "error_type", "rho", "seed", "method", "consumer", "tag"]


def read_rows(patterns: list[str], tags: list[str] | None) -> pd.DataFrame:
    """All rows with status ok or degenerate from the matching raw.csv files, with their file path."""
    frames = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern, recursive=True)):
            frame = pd.read_csv(path, dtype={"tag": str})
            frame["tag"] = frame["tag"].fillna("")
            frame["raw_path"] = path
            frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[rows["status"].isin(["ok", "degenerate"])]
    if tags:
        rows = rows[rows["tag"].isin(tags)]
    for column in ("wall_seconds", "prep_seconds", "train_seconds", "probe_runs", "train_seed", "test_acc"):
        if column in rows.columns:
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
    return rows.reset_index(drop=True)


def info_of(raw_path: str, row: pd.Series, artifact_roots: list[str]) -> dict | None:
    """The cell's info.json, from the artifacts folder beside the raw.csv or under a given root."""
    raw = Path(raw_path)
    rel = Path(str(row["dataset"])) / f"rho{row['rho']}" / f"seed{int(row['seed'])}" / str(row["method"]) / "info.json"
    candidates = [raw.parent / "artifacts" / rel]
    job = raw.parent.parent.name if raw.parent.name == "f2" else raw.parent.name
    candidates += [Path(root) / job / rel for root in artifact_roots] + [Path(root) / rel for root in artifact_roots]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text())
    return None


def probe_info(info: dict | None) -> dict:
    """Short-run count, their summed seconds and the screened candidate count of a CARVEPrep cell."""
    if not info:
        return {}
    scores = info.get("candidate_scores") or {}
    record = info.get("adoption_record") or {}
    probe_seeds = int((info.get("config") or {}).get("probe_seeds", 3))
    out = {"n_screened": sum(1 for k, v in scores.items()
                             if "|" not in k and k not in ("n_finetuned", "finetune_seconds") and v is not None)}
    if "n_finetuned" in scores:
        out["n_finalists"] = int(scores["n_finetuned"])
        out["short_runs_info"] = int(scores["n_finetuned"]) * probe_seeds
        out["short_run_seconds"] = float(scores.get("finetune_seconds", np.nan))
    if record.get("probe_runs") is not None:
        out["short_runs_info"] = int(record["probe_runs"])
    return out


def cell_table(rows: pd.DataFrame, artifact_roots: list[str]) -> pd.DataFrame:
    """One row per cell: wall, preparation, training and short-run statistics."""
    has_recorded_prep = "prep_seconds" in rows.columns and rows["prep_seconds"].notna().any()
    nofix = rows[rows["method"] == "nofix"].set_index(["dataset", "seed", "train_seed", "tag"])["wall_seconds"]
    nofix = nofix[~nofix.index.duplicated()]
    out = []
    for key, cell in rows.groupby(CELL, sort=True, dropna=False):
        rec = dict(zip(CELL, key))
        wall = cell["wall_seconds"].to_numpy(dtype=float)
        rec.update({"n_runs": len(cell), "wall_mean": wall.mean(), "wall_min": wall.min(), "wall_max": wall.max()})
        if has_recorded_prep and cell["prep_seconds"].notna().all():
            prep = cell["prep_seconds"].to_numpy(dtype=float)
            train = cell["train_seconds"].to_numpy(dtype=float)
            rec.update({"prep_seconds": prep.mean(), "prep_spread": prep.max() - prep.min(),
                        "train_mean": train.mean(), "prep_source": "recorded"})
            if "probe_runs" in cell.columns and cell["probe_runs"].notna().any():
                rec["short_runs"] = int(cell["probe_runs"].dropna().iloc[0])
        else:
            # Estimate preparation time from the mean elapsed-time difference against seed-matched NoFix runs.
            base = [nofix.get((rec["dataset"], rec["seed"], ts, rec["tag"]), np.nan) for ts in cell["train_seed"]]
            est = wall - np.asarray(base, dtype=float)
            if rec["method"] == "nofix":
                prep, source = 0.0, "nofix_is_training_only"
            elif np.isfinite(est).all():
                prep, source = float(np.clip(est.mean(), 0.0, wall.min())), "est_minus_nofix_clipped"
            else:
                prep, source = np.nan, "no_nofix_reference"
            rec.update({"prep_seconds": prep, "prep_spread": float(est.max() - est.min()) if np.isfinite(est).all() else np.nan,
                        "train_mean": wall.mean() - prep, "prep_source": source,
                        "prep_upper": wall.min(), "total_lower": wall.sum() - (len(wall) - 1) * wall.min(),
                        "total_upper": wall.sum()})
        info = probe_info(info_of(cell["raw_path"].iloc[0], cell.iloc[0], artifact_roots))
        rec.update(info)
        if "short_runs" not in rec and "short_runs_info" in rec:
            rec["short_runs"] = rec["short_runs_info"]
        # Count preparation once and include all recorded training runs.
        rec["total_seconds"] = rec["prep_seconds"] + rec["train_mean"] * rec["n_runs"] \
            if np.isfinite(rec.get("prep_seconds", np.nan)) else np.nan
        if rec.get("prep_source") == "recorded":
            rec["prep_upper"], rec["total_lower"] = rec["prep_seconds"], rec["total_seconds"]
            rec["total_upper"] = rec["total_seconds"]
        out.append(rec)
    table = pd.DataFrame(out)
    for column in ("short_runs", "n_finalists", "n_screened", "short_run_seconds"):
        if column not in table.columns:
            table[column] = np.nan
    return table


def fmt(value, digits=1) -> str:
    """Number for a markdown cell, empty for a missing value."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def markdown(table: pd.DataFrame, title: str, sources: list[str]) -> str:
    """The cell table and the per-method means over tables as markdown."""
    lines = [f"# {title}", "", "Inputs: " + ", ".join(sources), "",
             "Definitions. DeleteAll leaves no trainable record on Adult, Hospitals and Tax, so its train mean covers the other 15 cells while its wall mean covers all 30. wall is the wall_seconds column of raw.csv (the preparation plus that row's final "
             "training), reported per cell as mean, minimum and maximum over the runs. prep is the recorded "
             "prep_seconds when the column exists. Without that column P is not identified in wall_i = P + T_i, "
             "so prep is the mean of wall minus the NoFix wall of the same table and training seed, clipped to "
             "[0, smallest wall] and marked in the prep_source column. The bounds are P at most the smallest wall "
             "and a cell total between sum(wall) - (runs - 1) * smallest wall and sum(wall). "
             "train = mean wall - prep. total = prep + train * runs = sum(wall) - (runs - 1) * prep. short_runs is "
             "the number of short post-training runs of the adoption step and short_s their summed seconds "
             "(finetune_seconds in info.json). The logs do not record the device, so on a shared machine wall "
             "clock is an upper bound on compute.", ""]
    nofix_total = table[table["method"] == "nofix"].groupby(["dataset", "tag"])["total_seconds"].mean()
    table = table.copy()
    table["x_nofix"] = [row.total_seconds / nofix_total.get((row.dataset, row.tag), np.nan)
                        for row in table.itertuples()]
    lines += ["## Per-method mean over tables", "",
              "| method | tag | tables | wall mean | prep mean | train mean | total mean | total over NoFix "
              "| short_runs mean | short_s mean |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    summary = table.groupby(["method", "tag"]).agg(n=("dataset", "nunique"), wall=("wall_mean", "mean"),
                                                   prep=("prep_seconds", "mean"), train=("train_mean", "mean"),
                                                   total=("total_seconds", "mean"), ratio=("x_nofix", "mean"),
                                                   short=("short_runs", "mean"), short_s=("short_run_seconds", "mean"))
    for (method, tag), r in summary.sort_values("total").iterrows():
        lines.append(f"| {method} | {tag} | {r.n} | {fmt(r.wall)} | {fmt(r.prep)} | {fmt(r.train)} | {fmt(r.total)} "
                     f"| {fmt(r.ratio, 2)} | {fmt(r.short, 1)} | {fmt(r.short_s)} |")
    lines += ["", "## Per cell", "",
              "| table | seed | method | tag | runs | wall mean | wall min | wall max | prep | prep range over "
              "training seeds | prep source | train | total | total lower | total upper | total over NoFix "
              "| finalists | screened | short_runs | short_s |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table.sort_values(["dataset", "total_seconds"]).itertuples():
        lines.append(f"| {r.dataset} | {r.seed} | {r.method} | {r.tag} | {r.n_runs} | {fmt(r.wall_mean)} | {fmt(r.wall_min)} "
                     f"| {fmt(r.wall_max)} | {fmt(r.prep_seconds)} | {fmt(r.prep_spread)} | {r.prep_source} "
                     f"| {fmt(r.train_mean)} | {fmt(r.total_seconds)} | {fmt(getattr(r, 'total_lower', np.nan))} "
                     f"| {fmt(getattr(r, 'total_upper', np.nan))} | {fmt(r.x_nofix, 2)} | {fmt(r.n_finalists, 0)} "
                     f"| {fmt(r.n_screened, 0)} | {fmt(r.short_runs, 0)} | {fmt(r.short_run_seconds)} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", nargs="+", required=True, help="raw.csv paths or globs")
    parser.add_argument("--tags", nargs="*", default=None, help="keep only these tags")
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--artifacts_roots", nargs="*", default=[],
                        help="extra roots holding <job>/<dataset>/rho<r>/seed<s>/<method>/info.json")
    parser.add_argument("--title", default="Cost table")
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_md", required=True)
    args = parser.parse_args()
    rows = read_rows(args.raw, args.tags)
    if args.methods:
        rows = rows[rows["method"].isin(args.methods + ["nofix"])]
    table = cell_table(rows, args.artifacts_roots)
    if args.methods:
        table = table[table["method"].isin(args.methods)]
    table.to_csv(args.out_csv, index=False)
    Path(args.out_md).write_text(markdown(table, args.title, args.raw))
    print(f"{len(rows)} rows -> {len(table)} cells, wrote {args.out_csv} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
