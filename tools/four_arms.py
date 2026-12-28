"""Compare the four combinations of data preparation and training-rule selection."""
from __future__ import annotations

import argparse

import pandas as pd

DEPLOYED = "e10_lr1e-05_full_k1"


def best_row(frame: pd.DataFrame, deployed: str = DEPLOYED) -> pd.Series:
    """Select by reference accuracy and break ties by the configured rule and seed order."""
    frame = frame.assign(
        _deployed=(frame["rule"] == deployed).astype(int),
        _epochs=frame["rule"].str.extract(r"e(\d+)_", expand=False).astype(float),
        _lr=frame["rule"].str.extract(r"lr([0-9e.\-]+)", expand=False).astype(float),
        _lora=frame["rule"].str.contains("lora").astype(int),
        _estimators=frame["rule"].str.extract(r"k(\d+)", expand=False).astype(float).fillna(0))
    ranked = frame.sort_values(["ref_acc", "_deployed", "_epochs", "_lr", "_lora", "_estimators", "train_seed"],
                               ascending=[False, False, True, True, True, True, True])
    return ranked.iloc[0]


def arms(frame: pd.DataFrame, common_grid: bool = True, deployed: str = DEPLOYED) -> pd.DataFrame:
    """Extract the baseline, data-only, model-only and joint results for each cell."""
    frame = frame[frame["status"] == "ok"].copy()
    for column in ("ref_acc", "test_acc", "train_seed", "epochs", "lr", "train_seconds"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    out = []
    for (dataset, seed, error_type, rho), cell in frame.groupby(["dataset", "seed", "error_type", "rho"]):
        sides = {side: group for side, group in cell.groupby("data_side")}
        if "nofix" not in sides or "carveprep" not in sides:
            continue
        nofix, prep = sides["nofix"], sides["carveprep"]
        if common_grid:
            shared = set(nofix["rule"]) & set(prep["rule"])
            if deployed not in shared:
                continue
            nofix, prep = nofix[nofix["rule"].isin(shared)], prep[prep["rule"].isin(shared)]
        base = best_row(nofix[nofix["rule"] == deployed], deployed)
        data_only = best_row(prep[prep["rule"] == deployed], deployed)
        # Select the training rule and seed by reference accuracy on the unchanged table.
        model_only = best_row(nofix, deployed)
        joint = best_row(prep, deployed)
        row = {"dataset": dataset, "seed": seed, "error_type": error_type, "rho": rho,
               "baseline": base["test_acc"], "data_only": data_only["test_acc"],
               "model_only": model_only["test_acc"], "joint": joint["test_acc"],
               "rule_model_only": model_only["rule"], "rule_joint": joint["rule"],
               "ref_baseline": base["ref_acc"], "ref_data_only": data_only["ref_acc"],
               "ref_model_only": model_only["ref_acc"], "ref_joint": joint["ref_acc"],
               "n_rules": int(prep["rule"].nunique()), "n_rules_model": int(nofix["rule"].nunique()),
               "seeds_per_rule": int(prep.groupby("rule").size().min())}
        row["gain_data"] = row["data_only"] - row["baseline"]
        row["gain_model"] = row["model_only"] - row["baseline"]
        row["gain_joint"] = row["joint"] - row["baseline"]
        row["interaction"] = (row["joint"] - row["model_only"]) - (row["data_only"] - row["baseline"])
        row["joint_over_best_single"] = row["joint"] - max(row["data_only"], row["model_only"])
        out.append(row)
    return pd.DataFrame(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("raw", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--all_rules", action="store_true",
                        help="let each side search every rule it ran, instead of the rules both ran")
    args = parser.parse_args()
    frame = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in args.raw], ignore_index=True)
    table = arms(frame, common_grid=not args.all_rules)
    table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table[["dataset", "baseline", "data_only", "model_only", "joint", "interaction",
                     "rule_model_only", "rule_joint"]].to_string(index=False))
        if len(table):
            print("mean gains: data %.4f model %.4f joint %.4f interaction %.4f" % (
                table["gain_data"].mean(), table["gain_model"].mean(), table["gain_joint"].mean(),
                table["interaction"].mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
