"""Compute TEP accuracy, balanced accuracy and minority recall from the stored evaluation records."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

RANKED_METHODS = ["nofix", "repairall", "deleteall", "downweightall", "random_delete",
                  "activeclean", "picket", "cleanlab", "prior_align", "raha_baran", "boostclean", "jellyfish",
                  "dsir", "el2n", "rho_loss", "influence", "dataoob", "herding", "grand",
                  "carveprep", "carveprep_cert"]
NAMES = {"nofix": "NoFix", "repairall": "RepairAll", "deleteall": "DeleteAll", "downweightall": "DownweightAll",
         "random_delete": "RandomDelete", "activeclean": "ActiveClean", "picket": "Picket", "cleanlab": "Cleanlab",
         "prior_align": "PriorAlign", "raha_baran": "Raha+Baran", "boostclean": "BoostClean",
         "jellyfish": "Jellyfish", "dsir": "DSIR", "el2n": "EL2N", "rho_loss": "RHO-LOSS",
         "influence": "Ref. likelihood", "dataoob": "Data-OOB", "herding": "Herding", "grand": "GraNd",
         "carveprep": "CARVEPrep", "carveprep_cert": "CARVEPrep-Cert", "clean": "Clean (oracle)",
         "carveprep_topk": "carveprep_topk (not ranked)", "prior_only": "PriorOnly (not ranked)",
         "structural_only": "StructuralOnly (not ranked)", "forgetting": "Forgetting (not ranked)"}
METRICS = ["test_acc", "balanced_acc", "minority_recall"]


def balanced_from_counts(row: pd.Series) -> float:
    """Recover both diagonal entries of a binary TEP confusion matrix before averaging recall."""
    counts = json.loads(row.test_counts) if 'test_counts' in row else {'0': 29, '1': 261}
    normal, faulty = counts['0'], counts['1']
    total = normal + faulty
    correct = int(row.test_correct) if 'test_correct' in row else round(row.test_acc * total)
    if 'correct_counts' in row:
        hits = json.loads(row.correct_counts)
        normal_hits = hits['0']
        if normal_hits + hits['1'] != correct:
            raise ValueError('Inconsistent class hit counts')
    elif 'pred_counts' in row:
        predicted_normal = json.loads(row.pred_counts).get('0', 0)
        normal_hits, remainder = divmod(correct + predicted_normal - faulty, 2)
        if remainder:
            raise ValueError('Inconsistent prediction totals')
    else:
        candidates = [hits for hits in range(normal + 1) if 0 <= correct - hits <= faulty
                      and abs((hits / normal + (correct - hits) / faulty) / 2 - row.balanced_acc) < 0.00005]
        if len(candidates) != 1:
            raise ValueError('Expected one pair of class hit counts for the within-budget run')
        normal_hits = candidates[0]
    faulty_hits = correct - normal_hits
    if total != row.n_test or not (0 <= normal_hits <= normal and 0 <= faulty_hits <= faulty):
        raise ValueError('Class counts outside the test split')
    return (normal_hits / normal + faulty_hits / faulty) / 2


def short_name(dataset: str) -> str:
    """The scenario label: F01 for the base scenario, F<nn> for tep/fault<nn>."""
    return "F01" if dataset == "tep" else "F" + dataset.rsplit("fault", 1)[-1]


def recorded_values(items: list[str]) -> dict:
    """Index recorded test accuracy by scenario and method."""
    out: dict = {}
    for item in items:
        method, _, path = item.rpartition("=")
        frame = pd.read_csv(path)
        for row in frame.itertuples():
            if pd.notna(row.test_acc):
                out[(row.dataset, method or row.method)] = row.test_acc
    return out


def majority_accuracy(rows: pd.DataFrame) -> dict:
    """Compute each scenario's majority-class accuracy from ``test_counts``."""
    out = {}
    for dataset, cell in rows.groupby("dataset"):
        counts = json.loads(cell["test_counts"].dropna().iloc[0])
        out[dataset] = max(counts.values()) / sum(counts.values())
    return out


def select_run(cell: pd.DataFrame) -> pd.Series:
    """The run with the highest reference accuracy, ties to the smallest training seed."""
    cell = cell.sort_values("train_seed")
    ref = pd.to_numeric(cell["ref_acc"], errors="coerce")
    if ref.notna().any():
        return cell.loc[ref.idxmax()] if ref.idxmax() is not None else cell.iloc[0]
    return cell.iloc[0]


def ranks(values: pd.Series) -> pd.Series:
    """Competition ranks, higher value better (4-decimal values, so equal printed values tie)."""
    return values.round(4).rank(ascending=False, method="min")


def build(rows: pd.DataFrame, recorded: dict) -> pd.DataFrame:
    """One row per (scenario, method) with both readings, the runs, the recorded value and the ranks."""
    majority = majority_accuracy(rows)
    out = []
    for (dataset, method), cell in rows.groupby(["dataset", "method"]):
        cell = cell.copy()
        for m in METRICS:
            cell[m] = pd.to_numeric(cell[m], errors="coerce")
        sel = select_run(cell)
        ts0 = cell[cell["train_seed"] == 0]
        rec = {"dataset": dataset, "scenario": short_name(dataset), "method": method,
               "n_runs": len(cell), "statuses": ",".join(sorted(set(cell["status"]))),
               "recorded_test_acc": recorded.get((dataset, method), np.nan),
               "ts0_test_acc": float(ts0["test_acc"].iloc[0]) if len(ts0) else np.nan,
               "selected_train_seed": int(sel["train_seed"]), "selected_ref_acc": sel["ref_acc"],
               "runs_test_acc": "/".join(f"{v:.4f}" for v in cell.sort_values("train_seed")["test_acc"]),
               "runs_balanced_acc": "/".join(f"{v:.4f}" for v in cell.sort_values("train_seed")["balanced_acc"]),
               "runs_all_majority": "/".join(str(int(v)) for v in cell.sort_values("train_seed")["all_test_majority"]),
               "pred_counts_selected": sel["pred_counts"], "split_check": cell["split_check"].iloc[0]}
        for m in METRICS:
            rec[f"{m}_mean3"] = float(cell[m].mean())
            rec[f"{m}_sel"] = float(sel[m])
        at_majority = cell["test_acc"].round(4) == round(majority[dataset], 4)
        rec["n_runs_at_majority_acc"] = int(at_majority.sum())
        rec["n_runs_at_majority_acc_all_majority"] = int((at_majority
                                                          & (cell["all_test_majority"].astype(int) == 1)).sum())
        rec["sel_all_majority"] = int(sel["all_test_majority"])
        out.append(rec)
    table = pd.DataFrame(out)
    ranked = table["method"].isin(RANKED_METHODS)
    for m in ("test_acc", "balanced_acc"):
        for reading in ("mean3", "sel"):
            col = f"{m}_{reading}"
            table[f"rank_{col}"] = np.nan
            for dataset in table["dataset"].unique():
                idx = ranked & (table["dataset"] == dataset)
                table.loc[idx, f"rank_{col}"] = ranks(table.loc[idx, col])
    return table


def fmt(v, d=4):
    """Number for a markdown cell, empty for a missing value."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{float(v):.{d}f}"


def markdown(table: pd.DataFrame, rows: pd.DataFrame, sources: list[str]) -> str:
    """The summary tables as markdown."""
    scenarios = sorted(set(table["dataset"]), key=short_name)
    majority = majority_accuracy(rows)
    order = [m for m in RANKED_METHODS + ["clean", "carveprep_topk", "prior_only", "structural_only", "forgetting"]
             if m in set(table["method"])]
    test_counts = {short_name(d): rows.loc[rows["dataset"] == d, "test_counts"].dropna().iloc[0] for d in scenarios}
    L = ["# TEP balanced accuracy of re-trained cached tables", "",
         "Inputs: " + ", ".join(sources), "",
         "Test records per scenario: " + ", ".join(f"{k} {v}" for k, v in test_counts.items()) + ". "
         "Majority-class accuracy: " + ", ".join(f"{short_name(d)} {majority[d]:.4f}" for d in scenarios) + ". "
         "mean3 is the mean over the training runs. sel is the run with the highest reference accuracy, ties to the "
         "smallest training seed. Minority recall is the recall of the smallest test class. Ranks are among the "
         f"{len(RANKED_METHODS)} non-oracle methods of the main comparison (Clean excluded), ties share the best "
         "rank. recorded is the value given by --recorded, ts0 is this re-training at training seed 0.", ""]
    # counts
    runs = rows.copy()
    runs["test_acc"] = pd.to_numeric(runs["test_acc"], errors="coerce")
    ranked_runs = runs[runs["method"].isin(RANKED_METHODS)]
    at_majority = ranked_runs["test_acc"].round(4) == ranked_runs["dataset"].map(majority).round(4)
    one_class = ranked_runs["all_test_majority"].astype(int) == 1
    L += ["## Cells at exactly the majority-class accuracy", "",
          f"- This re-training, ranked methods, {len(ranked_runs)} runs: {int(at_majority.sum())} at the majority-class "
          f"accuracy, of which {int((at_majority & one_class).sum())} predict the majority class for every record. "
          f"Runs that predict only the majority class at another accuracy: {int((~at_majority & one_class).sum())}.", ""]
    sel = table[table["method"].isin(RANKED_METHODS)]
    sel_majority = sel["dataset"].map(majority).round(4)
    s_at = sel["test_acc_sel"].round(4) == sel_majority
    L += [f"- Reference-selected runs ({len(sel)} cells): {int(s_at.sum())} at the majority-class accuracy, of which "
          f"{int((s_at & (sel['sel_all_majority'] == 1)).sum())} predict the majority class for every record.", ""]
    if sel["recorded_test_acc"].notna().any():
        rec_at = sel["recorded_test_acc"].round(4) == sel_majority
        L += [f"- Recorded values ({int(sel['recorded_test_acc'].notna().sum())} cells): {int(rec_at.sum())} at the "
              f"majority-class accuracy. {int((rec_at & (sel['ts0_test_acc'].round(4) == sel_majority)).sum())} of "
              "these cells stay at it at training seed 0 of this re-training. The per-cell table lists both values.", ""]
    per = []
    for d in scenarios:
        mask = ranked_runs["dataset"] == d
        per.append(f"{short_name(d)} {int((at_majority & mask).sum())} of which "
                   f"{int((at_majority & one_class & mask).sum())}")
    L += ["- Per scenario (runs at the majority-class accuracy, of which all predictions in the majority class): "
          + ", ".join(per) + ".", ""]
    # wide tables
    for metric, label in (("test_acc", "Accuracy"), ("balanced_acc", "Balanced accuracy"),
                          ("minority_recall", "Minority-class recall")):
        for reading, reading_label in (("mean3", "mean over runs"), ("sel", "reference-selected run")):
            col = f"{metric}_{reading}"
            piv = table.pivot(index="method", columns="dataset", values=col).reindex(columns=scenarios)
            L += [f"## {label}, {reading_label}", "",
                  "| method | " + " | ".join(short_name(d) for d in scenarios) + " | mean | rank of mean |",
                  "|---|" + "---|" * (len(scenarios) + 2)]
            means = piv[scenarios].mean(axis=1)
            mean_ranks = ranks(means[[m for m in means.index if m in RANKED_METHODS]])
            for m in order:
                if m not in piv.index:
                    continue
                vals = []
                for d in scenarios:
                    v = piv.loc[m, d] if d in piv.columns else np.nan
                    rk = table.loc[(table.method == m) & (table.dataset == d), f"rank_{col}"] \
                        if metric != "minority_recall" else pd.Series(dtype=float)
                    r = f" ({int(rk.iloc[0])})" if len(rk) and pd.notna(rk.iloc[0]) else ""
                    vals.append(fmt(v) + r)
                L.append(f"| {NAMES.get(m, m)} | " + " | ".join(vals) + f" | {fmt(means[m])} | "
                         f"{int(mean_ranks[m]) if m in mean_ranks.index else ''} |")
            L.append("")
    L += ["## Per cell", "",
          "| scenario | method | recorded | ts0 | run accuracies | run balanced accuracies | runs with all predictions "
          "in the majority class | selected seed | selected ref | selected prediction counts | split_check | status |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table.sort_values(["dataset", "method"]).itertuples():
        L.append(f"| {r.scenario} | {NAMES.get(r.method, r.method)} | {fmt(r.recorded_test_acc)} | {fmt(r.ts0_test_acc)} "
                 f"| {r.runs_test_acc} | {r.runs_balanced_acc} | {r.runs_all_majority} | {r.selected_train_seed} "
                 f"| {r.selected_ref_acc} | {r.pred_counts_selected} | {r.split_check} | {r.statuses} |")
    return "\n".join(L) + "\n"


def main() -> int:
    """Read the raw rows, write the per-cell csv and the markdown summary."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", nargs="+", required=True, help="eval_cached csv paths or globs")
    p.add_argument("--recorded", nargs="*", default=[], metavar="[METHOD=]CSV",
                   help="recorded test accuracies to print next to the re-trained values")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--out_md", required=True)
    a = p.parse_args()
    files = sorted(f for g in a.raw for f in glob.glob(g))
    rows = pd.concat([pd.read_csv(f, dtype={"split_check": str}) for f in files], ignore_index=True)
    bad = rows[~rows["status"].isin(["ok", "degenerate"])]
    rows = rows[rows["status"].isin(["ok", "degenerate"])]
    for c in ("test_acc", "balanced_acc", "minority_recall", "train_seed", "all_test_majority"):
        rows[c] = pd.to_numeric(rows[c], errors="coerce")
    rows['balanced_acc'] = rows.apply(balanced_from_counts, axis=1)
    table = build(rows, recorded_values(a.recorded))
    table.to_csv(a.out_csv, index=False)
    md = markdown(table, rows, files if len(files) < 4 else [f"{a.raw[0]} ({len(files)} files)"])
    if len(bad):
        md += (f"\nRows not counted (status other than ok or degenerate): {len(bad)}\n"
               + bad[["dataset", "method", "train_seed", "status", "error"]].to_string() + "\n")
    Path(a.out_md).write_text(md)
    print(f"{len(rows)} rows, {len(table)} cells -> {a.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
