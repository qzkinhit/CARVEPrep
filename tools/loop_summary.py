"""Compare feedback rounds with a single preparation using the recorded scores."""
from __future__ import annotations

import argparse

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("raw", nargs="+")
    parser.add_argument("--final", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rounds = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in args.raw], ignore_index=True)
    finals = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in args.final], ignore_index=True)
    for frame, cols in ((rounds, ("round", "adopted", "auc_prior_used", "n_short_runs", "ref_acc")),
                        (finals, ("ref_acc", "test_acc", "train_seed", "n_short_runs"))):
        for c in cols:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
    keys = ["dataset", "seed", "mode", "tag"]
    out = []
    for key, group in finals[finals["status"] == "ok"].groupby(keys):
        best = group.sort_values(["ref_acc", "train_seed"], ascending=[False, True]).iloc[0]
        rr = rounds[(rounds["dataset"] == key[0]) & (rounds["seed"] == key[1]) & (rounds["mode"] == key[2])
                    & (rounds["tag"] == key[3])].sort_values("round")
        out.append({"dataset": key[0], "seed": key[1], "mode": key[2], "tag": key[3],
                    "chosen_policy": best["chosen_policy"], "test_acc": best["test_acc"],
                    "ref_acc": best["ref_acc"], "test_acc_mean": group["test_acc"].mean(),
                    "n_rounds": len(rr), "rounds_adopted": int(rr["adopted"].fillna(0).sum()),
                    "later_round_won": int((rr["adopted"].fillna(0)[rr["round"] > 0]).sum() > 0) if len(rr) else "",
                    "auc_prior_round0": rr["auc_prior_used"].iloc[0] if len(rr) else "",
                    "auc_prior_last": rr["auc_prior_used"].iloc[-1] if len(rr) else "",
                    "n_short_runs": best["n_short_runs"],
                    "policies": " > ".join(rr["chosen_policy"].tolist())})
    table = pd.DataFrame(out).sort_values(["dataset", "tag"])
    with pd.option_context("display.width", 240, "display.max_columns", 20):
        print(table.to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
