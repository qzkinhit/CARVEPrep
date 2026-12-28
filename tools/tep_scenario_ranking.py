"""Rank methods by balanced accuracy across Tennessee Eastman fault scenarios."""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", nargs="+", required=True, help="glob patterns of F2 raw.csv files")
    ap.add_argument("--metric", default="balanced_acc")
    ap.add_argument("--target", default="carveprep")
    ap.add_argument("--oracle", nargs="*", default=["clean"], help="methods left out of the ranking")
    ap.add_argument("--out_md", default=None)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    paths = sorted({p for pattern in args.raw for p in glob.glob(pattern)})
    runs = defaultdict(list)
    for path in paths:
        for r in csv.DictReader(open(path, newline="")):
            if r.get("status") != "ok":
                continue
            runs[(r["method"], r["dataset"], int(r["seed"]))].append(float(r[args.metric]))
    if not runs:
        raise SystemExit("no status=ok rows")
    sizes = {len(v) for v in runs.values()}
    if len(sizes) != 1:
        raise SystemExit(f"cells hold different numbers of runs: {sorted(sizes)}")
    cell = {k: float(np.mean(v)) for k, v in runs.items()}
    methods = sorted({m for m, _, _ in cell})
    scenarios = sorted({(d, s) for _, d, s in cell})
    missing = [(m, d, s) for m in methods for d, s in scenarios if (m, d, s) not in cell]
    if missing:
        raise SystemExit(f"missing cells, for example {missing[:5]}")
    ranked = [m for m in methods if m not in args.oracle]
    if args.target not in ranked:
        raise SystemExit(f"target {args.target} has no cells")

    L = [f"# {args.metric} over {len(scenarios)} scenarios ({sizes.pop()} runs per cell, {len(paths)} files)", "",
         "| method | mean over scenarios |", "|---|---|"]
    for m in sorted(methods, key=lambda m: -np.mean([cell[(m, d, s)] for d, s in scenarios])):
        L.append(f"| {m} | {np.mean([cell[(m, d, s)] for d, s in scenarios]):.4f} |")
    L += ["", f"## rank of {args.target} among the {len(ranked)} non-oracle methods per scenario", "",
          "| scenario | " + " | ".join(ranked) + f" | rank of {args.target} | tied with |", "|---" * (len(ranked) + 3) + "|"]
    first = strict = 0
    rows_out = []
    for d, s in scenarios:
        v = {m: cell[(m, d, s)] for m in ranked}
        c = v[args.target]
        better = [m for m in ranked if m != args.target and v[m] > c + 1e-9]
        ties = [m for m in ranked if m != args.target and abs(v[m] - c) <= 1e-9]
        if not better:
            first += 1
            strict += int(not ties)
        L.append(f"| {d} (seed {s}) | " + " | ".join(f"{v[m]:.4f}" for m in ranked) + f" | {len(better) + 1} | "
                 f"{', '.join(ties)} |")
        rows_out.append({"dataset": d, "seed": s, **{m: f"{v[m]:.6f}" for m in ranked}, "rank": len(better) + 1,
                         "ties": "+".join(ties)})
    L += ["", f"First or tied first: {first} of {len(scenarios)} scenarios (strictly first {strict}, tied first "
          f"{first - strict}).", "", f"## {args.target} minus each method, {args.metric}", "",
          "| method | mean difference (points) | W/T/L over scenarios | 95% interval over scenarios |", "|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for m in methods:
        if m == args.target:
            continue
        d = np.array([cell[(args.target, ds, s)] - cell[(m, ds, s)] for ds, s in scenarios])
        w, t, l = int((d > 1e-9).sum()), int((np.abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())
        idx = rng.integers(0, len(d), size=(10000, len(d)))
        bm = d[idx].mean(axis=1)
        L.append(f"| {m} | {100 * d.mean():+.2f} | {w}/{t}/{l} | [{100 * np.percentile(bm, 2.5):.1f}, "
                 f"{100 * np.percentile(bm, 97.5):.1f}] |")
    text = "\n".join(L) + "\n"
    if args.out_md:
        open(args.out_md, "w").write(text)
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
