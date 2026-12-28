"""Compare transferred tables and tables prepared with TabICL under the same in-context evaluator."""
from __future__ import annotations

import argparse
import csv
import filecmp
from collections import defaultdict
from pathlib import Path

import numpy as np

TABLES = ("adult", "beers", "breast_cancer", "flights", "hospitals", "tax")
LOOP_METHODS = ("nofix", "clean", "rho_loss", "influence")
SHOW = ("clean", "nofix", "jellyfish", "raha_baran", "rho_loss", "influence")


def last_rows(path: Path, consumer: str, seed_of: dict):
    """Select the final scored record for each key and require a single data seed per table."""
    last = {}
    for r in csv.DictReader(path.open()):
        if r["consumer"] != consumer:
            continue
        seed = int(r["seed"])
        if seed_of.setdefault(r["dataset"], seed) != seed:
            raise SystemExit(f"{path}: {r['dataset']} carries data seeds {seed_of[r['dataset']]} and {seed}")
        last[(r["dataset"], r["method"], int(r["model_seed"]))] = r
    return {k: v for k, v in last.items() if v["status"] != "failed"}


def preds_dir(raw_csv: Path) -> Path:
    return raw_csv.parent / "preds"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--transfer_raw", required=True)
    p.add_argument("--loop", nargs="+", required=True, help="k:DIR")
    p.add_argument("--loop_eval", nargs="+", required=True, help="k:CSV")
    p.add_argument("--reference_root", default=None)
    p.add_argument("--consumer", default="tabicl")
    p.add_argument("--out_md", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--reps", type=int, default=2000)
    args = p.parse_args()
    c = args.consumer
    loops = {int(s.split(":", 1)[0]): Path(s.split(":", 1)[1]) for s in args.loop}
    evals = {int(s.split(":", 1)[0]): Path(s.split(":", 1)[1]) for s in args.loop_eval}
    seed_of: dict = {}
    A = last_rows(Path(args.transfer_raw), c, seed_of)
    A_p = preds_dir(Path(args.transfer_raw))
    B = {k: last_rows(v, c, seed_of) for k, v in evals.items()}
    MS = (0, 1, 2)

    def corr(pdir: Path, ds: str, method: str, ms: int):
        f = pdir / ds / f"seed{seed_of[ds]}" / method / f"{c}_ms{ms}.npz"
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=False)
        return (z["y_pred"] == z["y_true"]).astype(float)

    seeds_done = {t: [k for k in sorted(B) if (t, "carveprep", k) in B[k]] for t in TABLES}
    tables = [t for t in TABLES if seeds_done[t] and all((t, m, ms) in A for m in ("jellyfish", "carveprep") for ms in MS)]

    cell = {}   # (row name, table) -> (acc, bal, correctness vector, n)

    def put(name, t, vals):
        if not vals or any(v[0] is None or v[1] is None for v in vals):
            return
        cell[(name, t)] = (np.mean([float(r["test_acc"]) for r, _ in vals]),
                           np.mean([float(r["balanced_acc"]) for r, _ in vals]),
                           np.mean([cv for _, cv in vals], axis=0), len(vals))

    for t in tables:
        put("carveprep [TabICL loop]", t,
            [(B[k].get((t, "carveprep", k)), corr(preds_dir(evals[k]), t, "carveprep", k)) for k in seeds_done[t]])
        put("carveprep [TabICL loop], all 3x3", t,
            [(B[k].get((t, "carveprep", ms)), corr(preds_dir(evals[k]), t, "carveprep", ms))
             for k in seeds_done[t] for ms in MS])
        put("carveprep [TabPFN loop, paper table]", t, [(A.get((t, "carveprep", ms)), corr(A_p, t, "carveprep", ms)) for ms in MS])
        for m in LOOP_METHODS:
            put(m, t, [(B[0].get((t, m, ms)), corr(preds_dir(evals[0]), t, m, ms)) for ms in MS])
        for m in sorted({k[1] for k in A}):
            if m in LOOP_METHODS or m == "carveprep":
                continue
            put(m, t, [(A.get((t, m, ms)), corr(A_p, t, m, ms)) for ms in MS])

    names = sorted({n for n, _ in cell})
    full = [n for n in names if all((n, t) in cell for t in tables)]

    def mean6(n, i=0):
        return float(np.mean([cell[(n, t)][i] for t in tables]))

    def boot(a, b, reps=args.reps):
        rng = np.random.default_rng(0)
        ds = [cell[(a, t)][2] - cell[(b, t)][2] for t in tables]
        point = float(np.mean([d.mean() for d in ds]))
        st = [np.mean([d[rng.integers(0, d.size, d.size)].mean() for d in ds]) for _ in range(reps)]
        lo, hi = np.percentile(st, [2.5, 97.5])
        return point, float(lo), float(hi)

    with open(args.out_csv, "w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["row", "dataset", "acc_mean", "bal_acc_mean", "n_runs"])
        for (n, t), v in sorted(cell.items()):
            wr.writerow([n, t, f"{v[0]:.4f}", f"{v[1]:.4f}", v[3]])

    L = ["# CARVEPrep with TabICL in the loop (in context only, no post-training)", "",
         f"Tables: {', '.join(tables)}, loop model seeds per table: "
         + ", ".join(f"{t} {seeds_done[t]}" for t in tables) + ". Data seed per table: "
         + ", ".join(f"{t} {seed_of[t]}" for t in tables) + f". Consumer for every row: {c} in context on the same clean "
         "test split.", ""]
    for i, lab in ((0, "accuracy"), (1, "balanced accuracy")):
        L += [f"## Test {lab}", "", "| row | " + " | ".join(tables) + " | mean |", "|---" * (len(tables) + 2) + "|"]
        order = ["carveprep [TabICL loop]", "carveprep [TabICL loop], all 3x3", "carveprep [TabPFN loop, paper table]"] + list(SHOW)
        for n in order:
            if n in full:
                L.append(f"| {n} | " + " | ".join(f"{cell[(n, t)][i]:.4f}" for t in tables) + f" | {mean6(n, i):.4f} |")
        L.append("")
    others = [n for n in full if not n.startswith("carveprep") and n != "clean"]
    L += ["## Rank and paired differences (accuracy, points = x100)", "",
          f"Rank of CARVEPrep [TabICL loop] among itself and the {len(others)} other non-oracle methods under TabICL:", "",
          "| table | rank | strongest other method (acc) |", "|---|---|---|"]
    for t in tables:
        pool = {n: cell[(n, t)][0] for n in others}
        pool["CARVEPrep [TabICL loop]"] = cell[("carveprep [TabICL loop]", t)][0]
        order = sorted(pool, key=lambda n: -pool[n])
        bo = max(others, key=lambda n: pool[n])
        L.append(f"| {t} | {order.index('CARVEPrep [TabICL loop]') + 1} of {len(pool)} | {bo} ({pool[bo]:.4f}) |")
    allpool = {n: mean6(n) for n in others}
    allpool["CARVEPrep [TabICL loop]"] = mean6("carveprep [TabICL loop]")
    o6 = sorted(allpool, key=lambda n: -allpool[n])
    best_other = max(others, key=lambda n: allpool[n])
    L.append(f"| six-table mean | {o6.index('CARVEPrep [TabICL loop]') + 1} of {len(allpool)} | {best_other} ({allpool[best_other]:.4f}) |")
    L += ["", "| CARVEPrep [TabICL loop] minus | diff [95% CI] | W/L over tables |", "|---|---|---|"]
    for b in ["nofix", "jellyfish", "rho_loss", "influence", "raha_baran", best_other, "carveprep [TabPFN loop, paper table]"]:
        if b not in full:
            continue
        pt, lo, hi = boot("carveprep [TabICL loop]", b)
        w = sum(cell[("carveprep [TabICL loop]", t)][0] > cell[(b, t)][0] + 1e-12 for t in tables)
        l_ = sum(cell[("carveprep [TabICL loop]", t)][0] < cell[(b, t)][0] - 1e-12 for t in tables)
        L.append(f"| {b} | {100 * pt:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] | {w}/{l_} |")
    L.append("")

    L += ["## Run facts per loop seed (f2 driver output, its test_acc is the lane's support-set scorer with the TabICL adapter of that seed)", "",
          "| table | loop seed | chosen policy | n_deleted | n_downweighted | n_repaired | prep s | lane acc carveprep | nofix | clean | rho_loss | influence |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tables:
        for k in seeds_done[t]:
            f = loops[k] / t / "raw.csv"
            if not f.exists():
                continue
            rr = {r["method"]: r for r in csv.DictReader(f.open())}
            cp = rr.get("carveprep", {})
            L.append(f"| {t} | {k} | {cp.get('chosen_policy', '')} | {cp.get('n_deleted', '')} | {cp.get('n_downweighted', '')} | "
                     f"{cp.get('n_repaired', '')} | {cp.get('prep_seconds', '')} | {cp.get('test_acc', '')} | "
                     + " | ".join(rr.get(m, {}).get("test_acc", "") for m in LOOP_METHODS) + " |")
    L.append("")
    if args.reference_root:
        L += ["## Byte identity of the tables rebuilt in loop seed 0 with the tables of the main comparison", "",
              "| table | nofix | clean | rho_loss | influence |", "|---|---|---|---|---|"]
        for t in tables:
            s = seed_of[t]
            res = []
            for m in LOOP_METHODS:
                x = loops[0] / t / "artifacts" / t / "rho0.4" / f"seed{s}" / m / "train.csv"
                y = Path(args.reference_root) / f"{t}_cheap" / "f2" / "artifacts" / t / "rho0.4" / f"seed{s}" / m / "train.csv"
                res.append("yes" if x.exists() and y.exists() and filecmp.cmp(x, y, shallow=False) else
                           ("no" if x.exists() and y.exists() else "missing"))
            L.append(f"| {t} | " + " | ".join(res) + " |")
        L.append("")
    Path(args.out_md).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
