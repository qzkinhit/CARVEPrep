"""Reference-selected tabular runs, action menus, training grids and feedback."""
from __future__ import annotations

import argparse
import glob
import random
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "results_raw" / "runs"
OUT = HERE.parent / "results_and_logs" / "paper"
FINAL = OUT
sys.path.insert(0, str(HERE.parent / "tools"))
from select_runs import select  # noqa: E402
from four_arms import DEPLOYED, arms  # noqa: E402

MAIN_TABLES = ("adult", "beers", "breast_cancer", "flights", "hospitals", "tax")
DATA_SEED = {"adult": 1, "flights": 1}
MAIN_RHO = 0.4
F2_COLUMNS = ["dataset", "consumer", "error_type", "rho", "seed", "method", "test_acc", "n_rows", "n_repaired",
              "n_deleted", "n_downweighted", "n_acted", "cells_changed", "mis_rewrite_rate", "n_gt_records",
              "wall_seconds", "chosen_policy", "status", "error"]


def read_all(pattern: str) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(glob.glob(str(RAW / pattern)))]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main_table(seeds: list[int]) -> None:
    runs = read_all("e6/*/f2/raw.csv")
    runs = runs[runs["consumer"].eq("train_set") & runs["tag"].eq("main")]      # three runs per cell, every method
    runs = runs[pd.to_numeric(runs["train_seed"], errors="coerce").isin(seeds)]
    runs = runs[[int(DATA_SEED.get(d, 0)) == int(s) for d, s in zip(runs["dataset"], runs["seed"])]]
    runs = runs[runs["status"].isin(["ok", "degenerate"])]
    runs.to_csv(OUT / "main_runs.csv", index=False)
    selected = select(runs, ["dataset", "consumer", "error_type", "rho", "seed", "method", "tag"])
    # Average elapsed time over all runs of the cell.
    wall = runs.assign(wall_seconds=pd.to_numeric(runs["wall_seconds"], errors="coerce")).groupby(["dataset", "method"]).wall_seconds.mean()
    selected["wall_seconds"] = [round(float(wall.loc[(d, m)]), 2) for d, m in zip(selected["dataset"], selected["method"])]
    FINAL.mkdir(exist_ok=True)
    keep = [c for c in F2_COLUMNS if c in selected.columns] + ["train_seed", "ref_acc", "n_runs", "test_acc_mean",
                                                                "test_acc_min", "test_acc_max"]
    selected[keep].to_csv(FINAL / "f2_merged.csv", index=False)
    print(f"main table: {len(runs)} runs -> {len(selected)} cells; seeds {seeds}")
    piv = selected.pivot(index="method", columns="dataset", values="test_acc").astype(float)
    piv["mean"] = piv.mean(axis=1)
    print(piv.sort_values("mean", ascending=False).round(4).head(6).to_string())


def menus(seeds: list[int]) -> None:
    runs = read_all("e1/*/f2/raw.csv")
    runs = runs[runs["consumer"].eq("train_set") & runs["status"].isin(["ok", "degenerate"])]
    runs = runs[pd.to_numeric(runs["train_seed"], errors="coerce").isin(seeds)]
    selected = select(runs, ["dataset", "consumer", "error_type", "rho", "seed", "method", "tag"])
    selected.to_csv(OUT / "e1_selected.csv", index=False)
    cp = selected[selected["method"].eq("carveprep")].copy()
    for c in ("test_acc", "n_rows", "n_repaired", "n_deleted", "n_downweighted", "n_repair_downweighted"):
        cp[c] = pd.to_numeric(cp[c], errors="coerce")
    cp["share_repair"] = cp["n_repaired"] / cp["n_rows"]
    cp["share_delete"] = cp["n_deleted"] / cp["n_rows"]
    cp["share_downweight"] = cp["n_downweighted"] / cp["n_rows"]
    cp["uses_repair"] = (cp["n_repaired"] > 0).astype(int)
    cp["uses_downweight"] = (cp["n_downweighted"] > 0).astype(int)
    cp["uses_delete"] = (cp["n_deleted"] > 0).astype(int)
    cp["retains_all"] = (cp["chosen_policy"] == "nofix").astype(int)
    grouped = cp.groupby(["error_type", "rho", "tag"]).agg(
        tables=("dataset", "nunique"), test_acc=("test_acc", "mean"),
        share_repair=("share_repair", "mean"), share_delete=("share_delete", "mean"),
        share_downweight=("share_downweight", "mean"), tables_repair=("uses_repair", "sum"),
        tables_downweight=("uses_downweight", "sum"), tables_delete=("uses_delete", "sum"),
        tables_nofix=("retains_all", "sum")).reset_index()
    full = grouped[grouped["tag"].eq("full")].set_index(["error_type", "rho"])["test_acc"]
    grouped["delta_vs_full"] = [r.test_acc - full.get((r.error_type, r.rho), np.nan) for r in grouped.itertuples()]
    anchors = selected[selected["method"].isin(["nofix", "clean", "deleteall", "repairall", "downweightall"])].copy()
    anchors["test_acc"] = pd.to_numeric(anchors["test_acc"], errors="coerce")
    anchor_means = anchors.groupby(["error_type", "rho", "method"])["test_acc"].mean().unstack()
    grouped = grouped.merge(anchor_means.reset_index(), on=["error_type", "rho"], how="left")
    grouped.to_csv(OUT / "e1_menus.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(grouped.round(4).to_string(index=False))


def joint() -> None:
    runs = read_all("e2/*/f6/raw.csv")
    if not len(runs):
        return
    table = arms(runs)
    table.to_csv(OUT / "e2_arms.csv", index=False)
    runs.to_csv(OUT / "e2_grid_runs.csv", index=False)
    rule_selection(runs)
    rule_budget(runs)
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(table[["dataset", "baseline", "data_only", "model_only", "joint", "interaction", "rule_model_only",
                     "rule_joint", "n_rules"]].round(4).to_string(index=False))
        print("means:", table[["gain_data", "gain_model", "gain_joint", "interaction", "joint_over_best_single"]].mean().round(4).to_dict())


def rule_budget(runs: pd.DataFrame) -> None:
    """Estimate reference-selected gains for different training-rule search budgets."""
    frame = runs[runs["status"].eq("ok")].copy()
    frame = frame[[int(DATA_SEED.get(d, 0)) == int(s) for d, s in zip(frame["dataset"], frame["seed"])]]
    for column in ("ref_acc", "test_acc", "train_seed"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.reset_index(drop=True)
    frame["_order"] = frame.index
    tables = [t for t in MAIN_TABLES if t in set(frame["dataset"])]
    out = []
    for side, side_frame in frame.groupby("data_side"):
        best, cost = {}, {}
        for (dataset, rule), group in side_frame.groupby(["dataset", "rule"]):
            row = group.sort_values(["ref_acc", "train_seed"], ascending=[False, True]).iloc[0]
            best[(dataset, rule)] = (float(row["ref_acc"]), int(row["train_seed"]), int(row["_order"]),
                                     float(row["test_acc"]))
            # Include the training cost of all evaluated rules.
            cost[(dataset, rule)] = float(pd.to_numeric(group["train_seconds"], errors="coerce").sum())
        rules = sorted({rule for _dataset, rule in best})
        if DEPLOYED not in rules:
            continue
        pool = [r for r in rules if r != DEPLOYED]
        rng = random.Random(0)
        for budget in (1, 2, 3, 4, 6, 8, 12, 16, 24, len(rules)):
            if budget > len(rules):
                continue
            draws = 1 if budget == len(rules) else 200
            means, seconds, per_table = [], [], {t: [] for t in tables}
            for _ in range(draws):
                subset = [DEPLOYED] + rng.sample(pool, budget - 1)
                accuracies, spent = [], []
                for dataset in tables:

                    # Break reference-score ties by the deployed rule, training seed and input order.
                    candidates = [(best[(dataset, r)][0], r == DEPLOYED, best[(dataset, r)][1],
                                   best[(dataset, r)][2], best[(dataset, r)][3])
                                  for r in subset if (dataset, r) in best]
                    if not candidates:
                        continue
                    candidates.sort(key=lambda c: (-c[0], not c[1], c[2], c[3]))
                    accuracies.append(candidates[0][4])
                    per_table[dataset].append(candidates[0][4])
                    spent.append(sum(cost.get((dataset, r), 0.0) for r in subset))
                means.append(sum(accuracies) / len(accuracies))
                seconds.append(sum(spent) / len(spent))
            row = {"data_side": side, "rules_tried": budget, "draws": draws,
                   "mean_test": sum(means) / len(means),
                   "search_seconds_per_table": sum(seconds) / len(seconds)}
            for dataset in tables:
                row[dataset] = sum(per_table[dataset]) / len(per_table[dataset])
            out.append(row)
    table = pd.DataFrame(out)
    for side, group in table.groupby("data_side"):
        at_one = float(group[group.rules_tried == 1].mean_test.iloc[0])
        table.loc[group.index, "gain_over_one_rule_pp"] = 100 * (group.mean_test - at_one)
    table.to_csv(OUT / "e2_rule_budget.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_columns", 20):
        shown = table[["data_side", "rules_tried", "mean_test", "gain_over_one_rule_pp",
                       "search_seconds_per_table", "flights"]].copy()
        shown["search_seconds_per_table"] = shown["search_seconds_per_table"].round(0)
        print(shown.round(4).to_string(index=False))


def rule_selection(runs: pd.DataFrame) -> None:
    """Compare reference-selected runs and the highest test accuracy for each table and data setting."""
    frame = runs[runs["status"].eq("ok")].copy()
    frame = frame[[int(DATA_SEED.get(d, 0)) == int(s) for d, s in zip(frame["dataset"], frame["seed"])]]
    for column in ("ref_acc", "test_acc", "train_seed"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    out = []
    for (dataset, side), cell in frame.groupby(["dataset", "data_side"]):
        deployed = cell[cell["rule"] == DEPLOYED]
        if not len(deployed):
            continue
        picked = cell.sort_values(["ref_acc", "train_seed"], ascending=[False, True]).iloc[0]
        deployed_mean = deployed["test_acc"].mean()
        best = cell["test_acc"].max()
        selection_gain = picked["test_acc"] - deployed_mean
        oracle_gain = best - deployed_mean
        out.append({"dataset": dataset, "data_side": side, "n_runs": len(cell),
                    "n_rules": int(cell["rule"].nunique()), "picked_rule": picked["rule"],
                    "picked_test": picked["test_acc"], "picked_ref": picked["ref_acc"],
                    "deployed_mean_test": deployed_mean, "mean_test_all": cell["test_acc"].mean(),
                    "best_test_in_grid": best, "selection_gain_pp": 100 * selection_gain,
                    "oracle_gain_pp": 100 * oracle_gain,
                    "captured_share": selection_gain / oracle_gain if abs(oracle_gain) > 1e-12 else ""})
    table = pd.DataFrame(out).sort_values(["dataset", "data_side"])
    table.to_csv(OUT / "e2_rule_selection.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(table[["dataset", "data_side", "n_rules", "picked_rule", "picked_test", "deployed_mean_test",
                     "selection_gain_pp", "oracle_gain_pp", "captured_share"]].round(4).to_string(index=False))


def loop() -> None:
    rounds = read_all("e3*/*/f4/raw.csv")
    finals = read_all("e3*/*/f4/final.csv")
    if not len(finals):
        return
    for frame, cols in ((rounds, ("round", "adopted", "auc_prior_used", "n_short_runs", "ref_acc", "winner_score",
                                  "incumbent_score", "nofix_score")),
                        (finals, ("ref_acc", "test_acc", "train_seed", "n_short_runs"))):
        for c in cols:
            if c in frame.columns:
                frame[c] = pd.to_numeric(frame[c], errors="coerce")
    out = []
    for key, group in finals[finals["status"].eq("ok")].groupby(["dataset", "seed", "mode", "tag"]):
        best = group.sort_values(["ref_acc", "train_seed"], ascending=[False, True]).iloc[0]
        rr = rounds[(rounds["dataset"] == key[0]) & (rounds["seed"] == key[1]) & (rounds["mode"] == key[2])
                    & (rounds["tag"] == key[3])].sort_values("round")
        out.append({"dataset": key[0], "seed": key[1], "mode": key[2], "tag": key[3],
                    "chosen_policy": best["chosen_policy"], "test_acc": best["test_acc"], "ref_acc": best["ref_acc"],
                    "test_acc_mean": group["test_acc"].mean(), "n_rounds": len(rr),
                    "rounds_adopted": int(rr["adopted"].fillna(0).sum()) if len(rr) else "",
                    "later_round_won": int((rr["adopted"].fillna(0)[rr["round"] > 0]).sum() > 0) if len(rr) else "",
                    "auc_prior_round0": rr["auc_prior_used"].iloc[0] if len(rr) else "",
                    "auc_prior_last": rr["auc_prior_used"].iloc[-1] if len(rr) else "",
                    "ref_round0": rr["ref_acc"].iloc[0] if len(rr) else "", "ref_last": rr["ref_acc"].iloc[-1] if len(rr) else "",
                    "n_short_runs": best["n_short_runs"], "policies": " > ".join(rr["chosen_policy"].tolist())})
    table = pd.DataFrame(out).sort_values(["tag", "dataset"])
    table.to_csv(OUT / "e3_loop.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))


def envelope(seeds: list[int]) -> None:
    """Find the highest test accuracy per table and action menu."""
    runs = read_all("e7env*/*/f7/raw.csv")
    if not len(runs):
        print("no envelope rows yet")
        return
    runs = runs[runs["status"].isin(["ok", "degenerate"])].copy()
    for c in ("test_acc", "ref_acc", "train_seed"):
        runs[c] = pd.to_numeric(runs[c], errors="coerce")
    runs = runs[runs["train_seed"].isin(seeds)]
    picked = (runs.sort_values(["ref_acc", "train_seed"], ascending=[False, True])
              .groupby(["dataset", "error_type", "rho", "candidate"], as_index=False).first())
    picked.to_csv(OUT / "e7_candidates.csv", index=False)
    rows = []
    for (regime, rho, dataset), cell in picked.groupby(["error_type", "rho", "dataset"]):
        entry = {"error_type": regime, "rho": rho, "dataset": dataset, "n_candidates": len(cell)}
        for menu in ("full", "delete_only", "no_downweight", "no_repair"):
            member = cell[cell["menus"].str.split("|").apply(lambda m: menu in m)]
            entry[f"env_{menu}"] = float(member["test_acc"].max()) if len(member) else np.nan
            entry[f"n_{menu}"] = int(len(member))
            best = member.sort_values(["ref_acc", "train_seed"], ascending=[False, True])
            entry[f"picked_{menu}"] = float(best["test_acc"].iloc[0]) if len(best) else np.nan
            entry[f"name_{menu}"] = str(best["candidate"].iloc[0]) if len(best) else ""
        rows.append(entry)
    table = pd.DataFrame(rows)
    for menu in ("delete_only", "no_downweight", "no_repair"):
        table[f"gap_{menu}"] = table["env_full"] - table[f"env_{menu}"]
    table[table["rho"].astype(float) == MAIN_RHO].to_csv(OUT / "e7_envelope.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        cols = ["error_type", "rho", "dataset", "n_candidates", "env_full", "env_delete_only",
                "env_no_downweight", "env_no_repair", "gap_delete_only", "picked_full", "name_full"]
        print(table[cols].round(4).to_string(index=False))
        for (regime, rho), g in table.groupby(["error_type", "rho"]):
            print(f"  {regime} rho={rho}: gap to retain-and-delete {100 * g.gap_delete_only.mean():+.2f} pp, "
                  f"strict wins {int((g.gap_delete_only > 1e-9).sum())}/{len(g)}, "
                  f"adoption gap {100 * (g.env_full - g.picked_full).mean():.2f} pp")


def certified(seeds: list[int]) -> None:
    root = "e5b"
    runs = read_all(f"{root}/*/f2/raw.csv")
    if not len(runs):
        return
    runs = runs.assign(tag=runs["tag"].str.replace("2$", "", regex=True))
    runs = runs[runs["consumer"].eq("train_set") & runs["status"].isin(["ok", "degenerate"])]
    runs = runs[pd.to_numeric(runs["train_seed"], errors="coerce").isin(seeds)]
    selected = select(runs, ["dataset", "consumer", "error_type", "rho", "seed", "method", "tag"])
    rows = []
    for info_path in (RAW / root).rglob("info.json"):
        info = json.loads(info_path.read_text())
        tag = str(info.get("tag", "")).rstrip("2")
        scores = info.get("candidate_scores") or {}
        evalues = {k.split("|")[0]: v for k, v in scores.items() if "|evalue" in k}
        finalists = [k[:-len("|finetune")] for k in scores
                     if k.endswith("|finetune") and "|evalue" not in k and "|acc_gain" not in k]
        chosen = info.get("chosen_policy", "")
        cell = selected[(selected["dataset"] == info["dataset"]) & (selected["tag"] == tag)]
        acc_gains = {k.split("|")[0]: v for k, v in scores.items() if "|acc_gain" in k}
        rows.append({"dataset": info["dataset"], "seed": info["seed"], "tag": tag, "chosen_policy": chosen,
                     "adopted": int(chosen != "nofix"), "evalue_chosen": evalues.get(chosen, np.nan),
                     "acc_gain_chosen": acc_gains.get(chosen, np.nan), "source": root,
                     "max_evalue": max(evalues.values()) if evalues else np.nan,
                     "threshold": max(len(finalists) - 1, 1) / 0.05, "n_finalists": len(finalists),
                     "test_acc": float(cell["test_acc"].iloc[0]) if len(cell) else np.nan,
                     "ref_acc": float(cell["ref_acc"].iloc[0]) if len(cell) else np.nan,
                     "n_deleted": info.get("n_deleted", ""), "n_repaired": info.get("n_repaired", ""),
                     "n_downweighted": info.get("n_downweighted", "")})
    table = pd.DataFrame(rows).sort_values(["tag", "dataset"])
    table.to_csv(OUT / "e5_certified.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))


def scale(seeds: list[int]) -> None:
    """Summarize selected runs and accuracy ranges at larger Adult and Tax pool sizes."""
    runs = read_all("e14scale/*/f2/raw.csv")
    if not len(runs):
        return
    certabs = runs[runs["tag"].astype(str).str.endswith("_certabs") & runs["status"].isin(["ok", "degenerate"])]
    if len(certabs):
        acc = pd.to_numeric(certabs["test_acc"], errors="coerce")
        pd.DataFrame([{"dataset": certabs["dataset"].iloc[0], "pool": int(str(certabs["tag"].iloc[0]).split("_")[0].replace("scale", "")),
                       "runs": len(certabs), "test_acc_min": acc.min(), "test_acc_max": acc.max(),
                       "policies": " ".join(sorted(set(certabs["chosen_policy"].astype(str))))}]).to_csv(OUT / "scale_certabs.csv", index=False)
    # pools are identified by the scaleN tags
    runs = runs[runs["tag"].astype(str).str.fullmatch(r"scale\d+")]
    runs = runs[runs["method"].isin(["carveprep", "nofix", "jellyfish", "raha_baran", "clean"]) & runs["status"].isin(["ok", "degenerate"])]
    if "consumer" in runs.columns:
        runs = runs[runs["consumer"].eq("train_set")]
    runs = runs[pd.to_numeric(runs["train_seed"], errors="coerce").isin(seeds)]
    if not len(runs):
        return
    runs = runs.assign(pool=runs["tag"].str.replace("scale", "", regex=False).astype(int))
    sel = select(runs, ["dataset", "pool", "method"])
    cols = [c for c in ("dataset", "pool", "method", "test_acc", "ref_acc", "train_seed", "n_runs", "test_acc_mean",
                        "test_acc_min", "test_acc_max", "n_rows", "n_repaired", "n_deleted", "n_downweighted",
                        "cells_changed", "chosen_policy", "wall_seconds") if c in sel.columns]
    table = sel[cols].sort_values(["dataset", "pool", "method"])
    core = table[table.method.isin(["carveprep", "nofix"])]
    complete = core.groupby(["dataset", "pool"]).method.nunique().eq(2).reindex(table.set_index(["dataset", "pool"]).index.unique(), fill_value=False)
    table = table.set_index(["dataset", "pool"])[complete].reset_index()
    if "tax10k" in set(table.dataset):
        table = table[table.dataset.ne("tax")]
    if not len(table):
        print("scale: no complete method comparison")
        return
    table.to_csv(OUT / "scale.csv", index=False)
    with pd.option_context("display.width", 200):
        print(table.to_string(index=False))


def four_arms_all(seeds: list[int]) -> None:
    """Compare the four data and training configurations for tabular and sensor experiments."""
    frames = []

    grid = read_all("e2/*/f6/raw.csv")
    if len(grid):
        grid = grid[pd.to_numeric(grid["train_seed"], errors="coerce").isin(seeds)]
        grid = grid[[int(DATA_SEED.get(d, 0)) == int(s) for d, s in zip(grid["dataset"], grid["seed"])]]
        table = arms(grid)
        table = table[table["dataset"].isin(MAIN_TABLES)]
        table.insert(0, "family", "main")
        table.insert(2, "pool", table["dataset"].map({"breast_cancer": 699, "hospitals": 1000}).fillna(2000).astype(int))
        frames.append(table)

    scale_rows = []
    for path in sorted(RAW.glob("e14scale/*_joint/f6/raw.csv")):
        stem = path.parents[1].name[: -len("_joint")]
        dataset, pool = stem.rsplit("_", 1)
        other = path.parents[2] / f"{stem}_modelonly" / "f6" / "raw.csv"
        if not other.exists():
            continue
        cell = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False),
                          pd.read_csv(other, dtype=str, keep_default_na=False)], ignore_index=True)
        cell = cell[pd.to_numeric(cell["train_seed"], errors="coerce").isin(seeds)]
        table = arms(cell)
        if not len(table):
            continue
        table.insert(0, "family", "scale")
        table.insert(2, "pool", int(pool))
        scale_rows.append(table)
    if scale_rows:
        frames.append(pd.concat(scale_rows, ignore_index=True))

    tep_rows = []
    for joint_dir in sorted((RAW / "e22tep").glob("*_joint")):
        scenario = joint_dir.name[: -len("_joint")]
        model_dir = joint_dir.parent / f"{scenario}_modelonly"
        parts = []
        for side, directory in (("carveprep", joint_dir), ("nofix", model_dir)):
            for raw in sorted(directory.glob("*/f2/raw.csv")):
                part = pd.read_csv(raw, dtype=str, keep_default_na=False)
                part["rule"] = raw.parents[1].name
                part["data_side"] = side
                parts.append(part)
        if not parts:
            continue
        cell = pd.concat(parts, ignore_index=True)
        cell = cell[pd.to_numeric(cell["train_seed"], errors="coerce").isin(seeds)]
        cell["epochs"] = cell["rule"].str.extract(r"e(\d+)_", expand=False)
        cell["lr"] = cell["rule"].str.extract(r"lr([0-9e.\-]+)", expand=False)
        cell["train_seconds"] = cell["wall_seconds"]
        table = arms(cell, deployed="e10_lr1e-05")
        if not len(table):
            continue
        table.insert(0, "family", "tep")
        table.insert(2, "pool", 960)
        tep_rows.append(table)
    if tep_rows:
        frames.append(pd.concat(tep_rows, ignore_index=True))

    if not frames:
        return
    table = pd.concat(frames, ignore_index=True)
    table["dataset"] = table["dataset"].str.replace("tep/fault", "tep_f", regex=False)
    table.to_csv(OUT / "fourarm.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(table[["family", "dataset", "pool", "baseline", "data_only", "model_only", "joint",
                     "gain_data", "gain_model", "gain_joint", "interaction"]].round(4).to_string(index=False))


def certified_tep(seeds: list[int]) -> None:
    """Write the six certified TEP scenario results for Table 10."""
    runs = read_all("e13abs/tep_*_cert/*/raw.csv")
    if not len(runs):
        return
    runs = runs[runs["method"].eq("carveprep") & runs["status"].isin(["ok", "degenerate"])]
    if "consumer" in runs.columns:
        runs = runs[runs["consumer"].eq("train_set")]
    sel = select(runs, ["dataset"])
    cols = [c for c in ("dataset", "test_acc", "ref_acc", "train_seed", "chosen_policy", "n_repaired", "n_deleted",
                        "n_downweighted", "cells_changed", "wall_seconds", "tag") if c in sel.columns]
    table = sel[cols].sort_values("dataset")
    expected = {"tep", "tep/fault04", "tep/fault05", "tep/fault07", "tep/fault12", "tep/fault14"}
    print(f"certified TEP cells: {len(table)} of {len(expected)}")
    if set(table["dataset"]) >= expected:
        table.to_csv(OUT / "certified_tep.csv", index=False)
        with pd.option_context("display.width", 200):
            print(table.to_string(index=False))


def adoption_traces() -> None:
    """Reconstruct the reference gains in the plotting order used for jitter in Figure 6(c)."""
    traces = []
    for relative in (HERE / 'metadata/adoption_order.txt').read_text().splitlines():
        info = json.loads((RAW / relative).read_text())
        scores = info['candidate_scores']
        finals = {key.removesuffix('|finetune'): value for key, value in scores.items()
                  if key.endswith('|finetune') and key.count('|') == 1}
        anchor = finals.pop('nofix')
        best = max(finals, key=finals.get)
        traces.append({'dataset': info['dataset'], 'error_type': info['error_type'], 'rho': info['rho'],
                       'tag': info['tag'], 'best_candidate': best, 'best_gain_pp': 100 * (finals[best] - anchor),
                       'anchor_score': anchor, 'adopted_policy': info['chosen_policy'],
                       'adopted': int(info['chosen_policy'] != 'nofix'), 'n_finetuned': scores['n_finetuned']})
    pd.DataFrame(traces).to_csv(OUT / 'adoption_threshold.csv', index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", default="0,1,2", help="training seeds admitted to selection in seed-filtered panels")
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    OUT.mkdir(exist_ok=True, parents=True)
    for name, fn in (("main", lambda: main_table(seeds)), ("menus", lambda: menus(seeds)),
                     ("envelope", lambda: envelope(seeds)), ("certified_tep", lambda: certified_tep(seeds)), ("fourarm", lambda: four_arms_all(seeds)), ("scale", lambda: scale(seeds)),
                     ("joint", joint), ("loop", loop), ("traces", adoption_traces),
                     ("certified", lambda: certified(seeds))):
        if args.only and name != args.only:
            continue
        print(f"\n===== {name} =====")
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
