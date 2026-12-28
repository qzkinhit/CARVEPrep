"""Summarize prediction accuracy and paired comparisons across downstream models."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

TABLES = ("adult", "beers", "breast_cancer", "flights", "hospitals", "tax")
MAIN_BASELINES = ("activeclean", "picket", "cleanlab", "prior_align", "raha_baran", "boostclean", "jellyfish",
                  "dsir", "el2n", "rho_loss", "influence", "dataoob", "herding", "grand")
CONSUMER_NAMES = {"tabpfn_icl": "TabPFN-v2 ICL (n_est=1)", "tabpfn_icl_e8": "TabPFN-v2 ICL (n_est=8)",
                  "tabicl": "TabICL", "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
                  "mlp": "MLP", "logreg": "LogReg"}
CONSUMER_ORDER = ("tabpfn_icl", "tabpfn_icl_e8", "tabicl", "xgboost", "lightgbm", "catboost", "mlp", "logreg")


def load(raw: Path):
    """Return the last record for each key, exceptions and per-cell scores."""
    last = {}
    for r in csv.DictReader(raw.open()):
        last[tuple(r[k] for k in ("dataset", "rho", "seed", "method", "consumer", "model_seed"))] = r
    rows = list(last.values())
    bad = [r for r in rows if r["status"] == "failed"]
    acc = defaultdict(list)    # (consumer, dataset, seed, method) -> list of (test_acc, bal, model_seed)
    for r in rows:
        if r["status"] == "failed":
            continue
        acc[(r["consumer"], r["dataset"], int(r["seed"]), r["method"])].append(
            (float(r["test_acc"]), float(r["balanced_acc"]), int(r["model_seed"])))
    return rows, bad, acc


def correctness(preds: Path, consumer, dataset, seed, method, model_seeds):
    """Average per-record correctness over model seeds when all prediction files are present."""
    vecs = []
    for ms in model_seeds:
        f = preds / dataset / f"seed{seed}" / method / f"{consumer}_ms{ms}.npz"
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=False)
        vecs.append((z["y_pred"] == z["y_true"]).astype(float))
    return np.mean(vecs, axis=0)


def boot_diff(preds, consumer, tables_seeds, a, b, model_seeds, reps=2000, rng_seed=0):
    """Bootstrap paired correctness differences within each table and data seed."""
    rng = np.random.default_rng(rng_seed)
    groups = []
    for ds, seeds in tables_seeds.items():
        per = []
        for s in seeds:
            ca = correctness(preds, consumer, ds, s, a, model_seeds)
            cb = correctness(preds, consumer, ds, s, b, model_seeds)
            if ca is None or cb is None:
                return None
            per.append(ca - cb)
        groups.append(per)
    point = float(np.mean([np.mean([d.mean() for d in per]) for per in groups]))
    stats = np.empty(reps)
    for k in range(reps):
        stats[k] = np.mean([np.mean([d[rng.integers(0, d.size, d.size)].mean() for d in per]) for per in groups])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", required=True, help="the csv written by transfer_eval.py")
    p.add_argument("--preds", type=Path, help="per-record predictions for paired bootstrap intervals")
    p.add_argument("--out_md", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--paper_f2", help="post-training results with dataset, method, test_acc and test_acc_mean")
    p.add_argument("--three_run", default=None, help="csv with dataset, method and mean3 columns")
    p.add_argument("--title", default="Transfer evaluation")
    p.add_argument("--reps", type=int, default=2000)
    args = p.parse_args()

    rows, bad, acc = load(Path(args.raw))
    preds = args.preds
    consumers = [c for c in CONSUMER_ORDER if any(k[0] == c for k in acc)]
    methods = sorted({k[3] for k in acc})
    seeds_of = defaultdict(set)
    for (c, ds, s, m) in acc:
        seeds_of[ds].add(s)
    model_seeds = sorted({ms for v in acc.values() for (_, _, ms) in v})

    # Average over model seeds before averaging over data seeds.
    cell = {}
    for c in consumers:
        for ds in TABLES:
            for m in methods:
                vals = [acc.get((c, ds, s, m)) for s in sorted(seeds_of[ds])]
                if not seeds_of[ds] or any(v is None or len(v) < len(model_seeds) for v in vals):
                    continue
                a = np.mean([np.mean([x[0] for x in v]) for v in vals])
                bal = np.mean([np.mean([x[1] for x in v]) for v in vals])
                sd = np.std([x[0] for v in vals for x in v], ddof=1) if sum(len(v) for v in vals) > 1 else 0.0
                cell[(c, ds, m)] = (a, bal, sd)

    with open(args.out_csv, "w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["consumer", "dataset", "method", "acc_mean", "bal_acc_mean", "acc_sd_over_runs",
                     "n_data_seeds", "n_model_seeds"])
        for (c, ds, m), (a, bal, sd) in sorted(cell.items()):
            wr.writerow([c, ds, m, f"{a:.4f}", f"{bal:.4f}", f"{sd:.4f}", len(seeds_of[ds]), len(model_seeds)])

    tables = [ds for ds in TABLES if all((c, ds, m) in cell for c in consumers for m in methods)]
    missing = [(c, ds, m) for c in consumers for ds in TABLES for m in methods
               if (c, ds, m) not in cell and seeds_of[ds]]
    others = [m for m in methods if m not in ("carveprep", "clean")]
    mains = [m for m in MAIN_BASELINES if m in methods]

    def mean6(c, m, k=0):
        return float(np.mean([cell[(c, ds, m)][k] for ds in tables]))

    L = [f"# {args.title}", ""]
    L.append(f"Tables in the mean: {', '.join(tables)} ({len(tables)}). Data seeds per table: "
             + ", ".join(f"{ds} {sorted(seeds_of[ds])}" for ds in TABLES if seeds_of[ds])
             + f". Model seeds: {model_seeds}. Methods: {len(methods)}. Scored keys: {len(rows)}, of which failed: "
             + f"{len(bad)}, degenerate (predict the sole surviving class or, for an empty table, "
             + f"the test-set majority): {sum(r['status'] == 'degenerate' for r in rows)}.")
    if missing:
        L.append(f"Cells missing (excluded from means): {len(missing)}, e.g. {missing[:6]}")
    L.append("")

    paper = {}
    three = {}
    if args.paper_f2:
        for r in csv.DictReader(open(args.paper_f2)):
            paper[(r["dataset"], r["method"])] = float(r["test_acc"])
            if r.get("test_acc_mean"):
                three[(r["dataset"], r["method"])] = float(r["test_acc_mean"])
    if args.three_run:
        for r in csv.DictReader(open(args.three_run)):
            three[(r["dataset"], r["method"])] = float(r["mean3"])
    if paper and "tabpfn_icl" in consumers:
        L += ["## Check: TabPFN-v2 in context on the Clean table against the recorded Clean row", "",
              "| table | ICL n_est=1 (model seeds averaged) | recorded Clean (post-trained, ref-selected run) | recorded Clean three-run mean |",
              "|---|---|---|---|"]
        for ds in TABLES:
            if ("tabpfn_icl", ds, "clean") in cell:
                L.append(f"| {ds} | {cell[('tabpfn_icl', ds, 'clean')][0]:.4f} | {paper.get((ds, 'clean'), float('nan')):.4f} | "
                         f"{three.get((ds, 'clean'), float('nan')):.4f} |")
        L.append("")

    def ranks(c, k=0):
        order = sorted([m for m in methods if m != "clean"], key=lambda m: -mean6(c, m, k))
        return {m: i + 1 for i, m in enumerate(order)}
    for k, label in ((0, "accuracy"), (1, "balanced accuracy")):
        L += [f"## Six-table mean {label} (rank among the {len(methods) - 1} non-oracle methods in parentheses)", ""]
        hdr = "| method | " + " | ".join(CONSUMER_NAMES[c] for c in consumers) + " |"
        if paper and k == 0:
            hdr += " recorded post-trained (ref-selected) | recorded post-trained three-run mean |"
        L += [hdr, "|---" * (len(consumers) + 1 + (2 if paper and k == 0 else 0)) + "|"]
        rk = {c: ranks(c, k) for c in consumers}
        order = sorted(methods, key=lambda m: -np.mean([mean6(c, m, k) for c in consumers]))
        for m in order:
            line = f"| {m} | " + " | ".join(
                f"{mean6(c, m, k):.4f}" + ("" if m == "clean" else f" ({rk[c][m]})") for c in consumers) + " |"
            if paper and k == 0:
                pv = [paper.get((ds, m)) for ds in tables]
                tv = [three.get((ds, m)) for ds in tables]
                line += (f" {np.mean(pv):.4f} |" if all(v is not None for v in pv) else " |")
                line += (f" {np.mean(tv):.4f} |" if all(v is not None for v in tv) else " |")
            L.append(line)
        L.append("")

    L += ["## CARVEPrep versus NoFix and the strongest comparison methods", "",
          "Strongest = highest six-table mean under that consumer. 'main' = among the 14 baselines of the main comparison, "
          "'any' = among all other non-oracle methods (including the anchors RepairAll, DeleteAll, DownweightAll, "
          "RandomDelete, PriorOnly, StructuralOnly and Forgetting). W/L counts tables where CARVEPrep's mean is higher / lower."]
    if preds is not None:
        L.append(f"Differences in percentage points with 95% paired bootstrap intervals over test records "
                 f"({args.reps} resamples), correctness averaged over model seeds.")
    columns = ["consumer", "CARVEPrep"]
    for label in ("NoFix", "strongest main", "strongest any"):
        columns.append(label)
        if preds is not None:
            columns.append(f"vs {label} [95% CI]")
        columns.append("W/L")
    L += ["", "| " + " | ".join(columns) + " |", "|---" * len(columns) + "|"]
    tables_seeds = {ds: sorted(seeds_of[ds]) for ds in tables}
    for c in consumers:
        best_main = max(mains, key=lambda m: mean6(c, m))
        best_any = max(others, key=lambda m: mean6(c, m))
        parts = [CONSUMER_NAMES[c], f"{mean6(c, 'carveprep'):.4f}"]
        for index, other in enumerate(("nofix", best_main, best_any)):
            parts.append((f"{other} " if index else "") + f"{mean6(c, other):.4f}")
            if preds is not None:
                interval = boot_diff(preds, c, tables_seeds, "carveprep", other, model_seeds, args.reps)
                if interval is None:
                    raise ValueError(f"Need paired predictions for {c} and {other} under {preds}")
                point, low, high = interval
                parts.append(f"{100 * point:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]")
            w = sum(cell[(c, ds, 'carveprep')][0] > cell[(c, ds, other)][0] + 1e-12 for ds in tables)
            l_ = sum(cell[(c, ds, 'carveprep')][0] < cell[(c, ds, other)][0] - 1e-12 for ds in tables)
            parts.append(f"{w}/{l_}")
        L.append("| " + " | ".join(parts) + " |")
    L.append("")

    L += ["## Per-table accuracy of key methods (mean over model seeds and data seeds)", ""]
    for c in consumers:
        best_main = max(mains, key=lambda m: mean6(c, m))
        keys = ["clean", "carveprep", "nofix", "jellyfish", "raha_baran", "rho_loss", "influence"]
        if best_main not in keys:
            keys.append(best_main)
        keys = [m for m in keys if m in methods]
        L += [f"### {CONSUMER_NAMES[c]} (strongest main baseline: {best_main})", "",
              "| method | " + " | ".join(tables) + " | mean |", "|---" * (len(tables) + 2) + "|"]
        for m in keys:
            L.append(f"| {m} | " + " | ".join(f"{cell[(c, ds, m)][0]:.4f}" for ds in tables) + f" | {mean6(c, m):.4f} |")
        rk_t = []
        for ds in tables:
            order = sorted([m for m in methods if m != "clean"], key=lambda m: -cell[(c, ds, m)][0])
            rk_t.append(str(order.index("carveprep") + 1))
        L.append("| CARVEPrep rank (of %d) | " % (len(methods) - 1) + " | ".join(rk_t) + " | |")
        L.append("")
    Path(args.out_md).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
