"""Summarize grouped experiments and paired bootstrap comparisons in CSV and Markdown."""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

TABLES = ("adult", "beers", "breast_cancer", "flights", "hospitals", "tax")
FIXED_POLICIES = ("nofix", "repairall", "deleteall", "downweightall", "mixed_91", "mixed_8449")
PLACEMENT_PREFIX = "gt_placement_"


def tag_of(arm: str) -> str:
    """The tag of an arm name, empty for a plain arm."""
    return arm.split("[", 1)[1][:-1] if "[" in arm else ""


def default_pairs(own_arms: list[str]) -> list[tuple[str, str]]:
    """Pair each CARVEPrep configuration with the other methods under the same tag."""
    return [(a, b) for a in own_arms if a.startswith("carveprep")
            for b in own_arms if b != a and tag_of(b) == tag_of(a)]


def arm_of(row: dict, plain_tags: set[str]) -> str:
    """The arm name of a row."""
    tag = row.get("tag", "")
    return row["method"] if tag in plain_tags else f"{row['method']}[{tag}]"


def read_rows(out_root: str, plain_tags: set[str], groups: list[str] | None) -> list[dict]:
    """Read run records and attach the group, job and experiment identifiers."""
    rows = []
    for path in sorted(glob.glob(os.path.join(out_root, "*", "*", "*", "raw.csv"))):
        group = path.split(os.sep)[-4]
        job = path.split(os.sep)[-3]
        if groups is not None and group not in groups:
            continue
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if "method" not in row and "variant" in row:
                    row["method"] = row["variant"]
                if "method" not in row or "dataset" not in row:
                    continue
                row["group"], row["job"] = group, job
                row["arm"] = arm_of(row, plain_tags)
                rows.append(row)
    return rows


def in_scope(group: str, row: dict, held_seeds: frozenset, held_groups: frozenset) -> bool:
    """True when a row enters the summary of the group under the held-out split of data seeds."""
    if not held_seeds:
        return True
    try:
        seed = int(row.get("seed"))
    except (TypeError, ValueError):
        return group not in held_groups
    return (seed in held_seeds) == (group in held_groups)


def as_float(v) -> float:
    """Parse a number or return NaN for nonnumeric input."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def cell_values(rows: list[dict], metric: str) -> dict:
    """{arm: {(table, seed): {"mean3": x, "refsel": y, "n": k}}} over status=ok rows."""
    runs = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok":
            continue
        runs[(r["arm"], r["dataset"], int(r["seed"]), r.get("error_type", ""))].append(r)
    out: dict = defaultdict(dict)
    for (arm, table, seed, _et), rs in runs.items():
        vals = [as_float(r.get(metric)) for r in rs]
        if not vals or np.all(np.isnan(vals)):
            continue
        best = sorted(rs, key=lambda r: (-as_float(r.get("ref_acc")), int(r.get("train_seed") or 0)))[0]
        out[arm][(table, seed)] = {"mean3": float(np.nanmean(vals)), "refsel": as_float(best.get(metric)),
                                   "n": len(rs)}
    return out


def call_rng(base_seed: int, *parts: str) -> np.random.Generator:
    """Seed each bootstrap comparison from its identifying fields and the base seed."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return np.random.default_rng([int(base_seed), int.from_bytes(digest[:16], "big")])


def boot_ci(per_table: dict, n_boot: int, rng) -> tuple[float, float, float]:
    """Mean of table means and its stratified bootstrap interval (seeds resampled within each table)."""
    tables = [t for t in per_table if len(per_table[t])]
    if not tables:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean([np.mean(per_table[t]) for t in tables]))
    draws = np.zeros(n_boot)
    for t in tables:
        x = np.asarray(per_table[t], dtype=float)
        idx = rng.integers(0, len(x), size=(n_boot, len(x)))
        draws += x[idx].mean(axis=1)
    draws /= len(tables)
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def paired(values: dict, a: str, b: str, key: str, n_boot: int, rng) -> dict | None:
    """Compute the paired difference over the cells shared by both methods."""
    if a not in values or b not in values:
        return None
    cells = sorted(set(values[a]) & set(values[b]))
    if not cells:
        return None
    per_table = defaultdict(list)
    for c in cells:
        per_table[c[0]].append(values[a][c][key] - values[b][c][key])
    tables = {}
    for t, d in per_table.items():
        lo, hi = (float("nan"), float("nan"))
        if len(d) > 1:
            idx = rng.integers(0, len(d), size=(n_boot, len(d)))
            m = np.asarray(d)[idx].mean(axis=1)
            lo, hi = float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
        tables[t] = {"n": len(d), "mean": float(np.mean(d)), "lo": lo, "hi": hi}
    point, lo, hi = boot_ci(per_table, n_boot, rng)
    diffs = [values[a][c][key] - values[b][c][key] for c in cells]
    return {"a": a, "b": b, "n_cells": len(cells), "n_tables": len(per_table), "mean": point, "lo": lo, "hi": hi,
            "cell_win": int(sum(d > 1e-9 for d in diffs)), "cell_tie": int(sum(abs(d) <= 1e-9 for d in diffs)),
            "cell_loss": int(sum(d < -1e-9 for d in diffs)),
            "table_win": int(sum(v["mean"] > 1e-9 for v in tables.values())),
            "table_loss": int(sum(v["mean"] < -1e-9 for v in tables.values())), "tables": tables}


def fmt(x, d=4):
    """Number for a markdown cell, empty for a missing value."""
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def is_placement_group(rows: list[dict]) -> bool:
    """Check whether the group consists of ground-truth placement runs."""
    return bool(rows) and all("placement" in r for r in rows)


def placement_lines(rows: list[dict]) -> list[str]:
    """Summarize fixed policies and placement outcomes by model seed."""
    lines: list[str] = []
    ok = [r for r in rows if r.get("status") == "ok"]
    seeds = sorted({int(r["train_seed"]) for r in ok})
    for tag in sorted({r.get("tag", "") for r in ok}):
        sub = [r for r in ok if r.get("tag", "") == tag]
        encoder = sorted({r.get("encoder", "") for r in sub})
        lines += [f"## tag {tag} (encoder {', '.join(encoder)})", "", "### fixed policies, test accuracy per model seed", "",
                  "| policy | " + " | ".join(f"m{s}" for s in seeds) + " | mean | ref_acc per seed | kappa | eta | n_kept |",
                  "|---|" + "---|" * (len(seeds) + 5)]
        methods = sorted({r["method"] for r in sub if not r["method"].startswith(PLACEMENT_PREFIX)},
                         key=lambda m: (FIXED_POLICIES.index(m) if m in FIXED_POLICIES else len(FIXED_POLICIES), m))
        acc = {}
        for m in methods:
            rs = {int(r["train_seed"]): r for r in sub if r["method"] == m}
            for s, r in rs.items():
                acc[(m, s)] = as_float(r["test_acc"])
            vals = [as_float(rs[s]["test_acc"]) for s in seeds if s in rs]
            r0 = next(iter(rs.values()))
            lines.append(f"| {m} | " + " | ".join(fmt(as_float(rs[s]["test_acc"])) if s in rs else "" for s in seeds)
                         + f" | {fmt(float(np.mean(vals)))} | "
                         + ", ".join(fmt(as_float(rs[s]["ref_acc"])) for s in seeds if s in rs)
                         + f" | {fmt(as_float(r0.get('kappa')))} | {fmt(as_float(r0.get('eta')))} | {r0.get('n_kept', '')} |")
        lines += ["", "### ground-truth placements against the mixed policy of the same model seed", "",
                  "| model seed | placements of | cells | n | min | mean | max | sd | mixed | mixed W/T/L |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for group in sorted({r["method"] for r in sub if r["method"].startswith(PLACEMENT_PREFIX)}):
            mixed = "mixed_" + group[len(PLACEMENT_PREFIX):]
            total = [0, 0, 0]
            pooled = []
            for s in seeds:
                vals = [as_float(r["test_acc"]) for r in sub if r["method"] == group and int(r["train_seed"]) == s]
                if not vals:
                    continue
                pooled += vals
                m_acc = acc.get((mixed, s), float("nan"))
                w = sum(m_acc > v for v in vals)
                t = sum(m_acc == v for v in vals)
                l = sum(m_acc < v for v in vals)
                total = [total[0] + w, total[1] + t, total[2] + l]
                cells = next(r.get("m_cells", "") for r in sub if r["method"] == group)
                lines.append(f"| {s} | {mixed} | {cells} | {len(vals)} | {fmt(min(vals))} | {fmt(float(np.mean(vals)))} | "
                             f"{fmt(max(vals))} | {fmt(float(np.std(vals, ddof=1)) if len(vals) > 1 else float('nan'))} | "
                             f"{fmt(m_acc)} | {w}/{t}/{l} |")
            if pooled:
                lines.append(f"| all | {mixed} |  | {len(pooled)} | {fmt(min(pooled))} | {fmt(float(np.mean(pooled)))} | "
                             f"{fmt(max(pooled))} | {fmt(float(np.std(pooled, ddof=1)) if len(pooled) > 1 else float('nan'))} |  | "
                             f"{total[0]}/{total[1]}/{total[2]} |")
        oov = [as_float(r.get("n_oov_cells")) for r in sub if r.get("n_oov_cells") not in (None, "")]
        if oov:
            lines += ["", f"Written ground-truth cells outside the encoder vocabulary per run: "
                          f"min {int(min(oov))}, max {int(max(oov))}."]
        lines.append("")
    return lines


def write_md(path: str, group: str, rows: list[dict], allrows: list[dict], pairs: list[tuple[str, str]] | None,
             single_class: bool, n_boot: int, seed: int, held: tuple[frozenset, frozenset]) -> None:
    """The markdown summary of one group."""
    lines = [f"# summary {group}", ""]
    held_seeds, held_groups = held
    allrows = [r for r in allrows if in_scope(group, r, held_seeds, held_groups)]
    rows = [r for r in rows if in_scope(group, r, held_seeds, held_groups)]
    if held_seeds and group in held_groups:
        lines += [f"- data seeds {', '.join(str(s) for s in sorted(held_seeds))} only", ""]
    status = defaultdict(int)
    for r in rows:
        status[r.get("status", "")] += 1
    lines.append(f"- rows: {len(rows)} ({', '.join(f'{k} {v}' for k, v in sorted(status.items()))})")
    bad = [r for r in rows if r.get("status") not in ("ok",)]
    for r in bad[:20]:
        lines.append(f"  - {r['job']} {r['arm']} ts{r.get('train_seed')} {r.get('status')}: {r.get('error', '')[:160]}")
    lines.append("")
    own_arms = sorted({r["arm"] for r in rows})
    present = {r["dataset"] for r in rows}
    tables = tuple(t for t in TABLES if t in present) + tuple(sorted(present - set(TABLES)))
    comparisons = pairs if pairs is not None else default_pairs(own_arms)
    placement = is_placement_group(rows)
    if placement:
        lines += placement_lines(rows)
    for metric in (("test_acc", "balanced_acc") if not placement else ()):
        values = cell_values(allrows, metric)
        if not any(a in values for a in own_arms):
            continue
        lines += [f"## {metric}: per-arm means of the training-seed mean (cells = table x data seed)", "",
                  "| arm | " + " | ".join(tables) + " | mean of tables | cells |",
                  "|---|" + "---|" * (len(tables) + 2)]
        for arm in own_arms:
            if arm not in values:
                continue
            by_t = defaultdict(list)
            for (t, s), v in values[arm].items():
                by_t[t].append(v["mean3"])
            tm = [np.mean(by_t[t]) if by_t[t] else float("nan") for t in tables]
            shown = [x for x in tm if not np.isnan(x)]
            lines.append(f"| {arm} | " + " | ".join(f"{fmt(x)} ({len(by_t[t])})" if by_t[t] else "" for x, t in
                                                   zip(tm, tables))
                         + f" | {fmt(np.mean(shown)) if shown else ''} | {len(values[arm])} |")
        lines.append("")
        for key in ("mean3", "refsel"):
            lines += [f"### paired differences A - B, {metric}, {key}", "",
                      "| A | B | mean of tables | 95% CI | cells W/T/L | tables W/L | per table mean (n) |",
                      "|---|---|---|---|---|---|---|"]
            for a, b in comparisons:
                res = paired(values, a, b, key, n_boot, call_rng(seed, group, metric, key, a, b))
                if res is None:
                    continue
                per = ", ".join(f"{t} {fmt(v['mean'])} ({v['n']})" for t, v in sorted(res["tables"].items()))
                lines.append(f"| {a} | {b} | {fmt(res['mean'])} | [{fmt(res['lo'])}, {fmt(res['hi'])}] | "
                             f"{res['cell_win']}/{res['cell_tie']}/{res['cell_loss']} | "
                             f"{res['table_win']}/{res['table_loss']} | {per} |")
            lines.append("")
    extra = [r for r in rows if r.get("probe_runs") not in (None, "")]
    if extra:
        lines += ["## cost (CARVEPrep-type rows)", "", "| arm | table | seed | chosen | probe_runs | prep_s | finalists |",
                  "|---|---|---|---|---|---|---|"]
        seen = set()
        for r in extra:
            k = (r["arm"], r["dataset"], r["seed"])
            if k in seen or not r.get("probe_runs") or r["probe_runs"] == "0" and "carveprep" not in r["arm"]:
                continue
            seen.add(k)
            lines.append(f"| {r['arm']} | {r['dataset']} | {r['seed']} | {r.get('chosen_policy', '')} | "
                         f"{r.get('probe_runs', '')} | {r.get('prep_seconds', '')} | {r.get('finalists', '')} |")
        lines.append("")
    if single_class:
        ok = [r for r in rows if r.get("status") == "ok" and r.get("balanced_acc") not in (None, "")]
        if ok:
            lines += ["## Runs with balanced accuracy 0.5 (one predicted class on a two-class task)", "",
                      "| arm | runs | runs at 0.5 | tables with such a run |", "|---|---|---|---|"]
            by_arm = defaultdict(list)
            for r in ok:
                by_arm[r["arm"]].append(r)
            for arm, rs in sorted(by_arm.items()):
                maj = [r for r in rs if abs(as_float(r["balanced_acc"]) - 0.5) < 1e-9]
                lines.append(f"| {arm} | {len(rs)} | {len(maj)} | "
                             f"{', '.join(sorted({r['dataset'].split('/')[-1] for r in maj}))} |")
            lines.append("")
    inj = [r for r in rows if r.get("cell_err_rate") not in (None, "")]
    if inj:
        lines += ["## actual injected error rates", "", "| table | seed | error_type | cell_err_rate | label_err_rate | "
                  "ref_cell | ref_label | detail |", "|---|---|---|---|---|---|---|---|"]
        seen = set()
        for r in inj:
            k = (r["dataset"], r["seed"], r.get("error_type"), r.get("ref_cell_err_rate"))
            if k in seen:
                continue
            seen.add(k)
            lines.append(f"| {r['dataset']} | {r['seed']} | {r.get('error_type')} | {r.get('cell_err_rate')} | "
                         f"{r.get('label_err_rate')} | {r.get('ref_cell_err_rate', '')} | {r.get('ref_label_err_rate', '')} | "
                         f"{r.get('inject_detail', '')[:200]} |")
        lines.append("")
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    """Write the summaries of every requested group."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out_root", required=True, help="folder holding <group>/<job>/<lane>/raw.csv")
    ap.add_argument("--dest", required=True, help="folder the summaries are written to")
    ap.add_argument("--groups", nargs="*", default=None,
                    help="group folders to read and summarize, default all (pairs can only use arms of these groups)")
    ap.add_argument("--pairs_file", default=None, help="JSON object: group name to a list of [A, B] arm pairs")
    ap.add_argument("--plain_tags", nargs="*", default=[], help="tags whose arms are named by the method alone")
    ap.add_argument("--single_class_groups", nargs="*", default=[],
                    help="groups that also report the runs with balanced accuracy 0.5")
    ap.add_argument("--held_out_seeds", nargs="*", type=int, default=[],
                    help="data seeds that enter only the groups of --held_out_groups")
    ap.add_argument("--held_out_groups", nargs="*", default=[], help="groups that read only the held-out data seeds")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0, help="base seed, each comparison derives its own generator")
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    allrows = read_rows(args.out_root, {""} | set(args.plain_tags), args.groups)
    groups = args.groups if args.groups is not None else sorted({r["group"] for r in allrows})
    pairs: dict = {}
    if args.pairs_file:
        with open(args.pairs_file) as handle:
            pairs = {g: [tuple(p) for p in v] for g, v in json.load(handle).items()}
    held = (frozenset(args.held_out_seeds), frozenset(args.held_out_groups))
    keep = ("group", "job", "arm", "dataset", "seed", "train_seed", "method", "tag", "error_type", "rho", "status",
            "test_acc", "balanced_acc", "macro_f1", "ref_acc", "best_epoch", "chosen_policy", "n_rows", "n_deleted",
            "n_repaired", "n_downweighted", "n_acted", "probe_runs", "prep_seconds", "train_seconds", "wall_seconds",
            "n_ref_used", "cell_err_rate", "label_err_rate", "ref_cell_err_rate", "ref_label_err_rate",
            "n_candidates", "finalists", "error", "placement", "m_cells", "n_kept", "kappa", "eta", "encoder",
            "n_oov_cells", "test_correct", "run_id")
    index = {}
    for group in groups:
        rows = [r for r in allrows if r["group"] == group]
        with open(os.path.join(args.dest, f"summary_{group}.csv"), "w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=keep, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keep})
        write_md(os.path.join(args.dest, f"summary_{group}.md"), group, rows, allrows, pairs.get(group),
                 group in args.single_class_groups, args.boot, args.seed, held)
        index[group] = {"rows": len(rows), "ok": sum(r.get("status") == "ok" for r in rows)}
    with open(os.path.join(args.dest, "summary_index.json"), "w") as handle:
        json.dump(index, handle, indent=1)
    print(json.dumps(index))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
