"""Summarize reference and test scores for each feedback mode."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

MODES = ("scheduled", "alternating", "posttrain_only", "prepare_then_train")


def cells(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per completed cell with its final test accuracy."""
    done = frame[frame["status"].eq("ok") & frame["final_test_acc"].notna()]
    return done.groupby(["dataset", "seed"], as_index=False)["final_test_acc"].first()


def shared_cells(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The (dataset, seed) pairs every mode completed."""
    keys = None
    for frame in frames.values():
        own = cells(frame)[["dataset", "seed"]]
        keys = own if keys is None else keys.merge(own, on=["dataset", "seed"])
    return keys if keys is not None else pd.DataFrame(columns=["dataset", "seed"])


def summarise(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict] = []
    common = shared_cells(frames)

    def add(metric, value, n, mode="", dataset="", seed="", round_=""):
        rows.append({"metric": metric, "mode": mode, "dataset": dataset, "seed": seed, "round": round_,
                     "value": round(float(value), 4) if value == value else "", "n": int(n)})

    for mode, frame in frames.items():
        own = cells(frame)
        on_common = own.merge(common, on=["dataset", "seed"])
        add("final_test_acc_mean", on_common["final_test_acc"].mean(), len(on_common), mode=mode)
        add("final_test_acc_mean_all_cells", own["final_test_acc"].mean(), len(own), mode=mode)
        for dataset, part in on_common.groupby("dataset"):
            add("final_test_acc_mean", part["final_test_acc"].mean(), len(part), mode=mode, dataset=dataset)
        ok = frame[frame["status"].eq("ok")]
        for round_, part in ok.groupby("round"):
            ref = pd.to_numeric(part["ref_acc"], errors="coerce")
            add("ref_acc_mean", ref.mean(), ref.notna().sum(), mode=mode, round_=int(round_))
        if mode == "alternating":
            later = ok[pd.to_numeric(ok["round"], errors="coerce") >= 1]      # Use the initial round as the first incumbent.
            add("declined_rounds_share", 1.0 - later["adopted"].astype(float).mean(), len(later), mode=mode)
            changed = ok.groupby(["dataset", "seed"])["chosen_policy"].nunique().gt(1)
            add("policy_change_share", changed.mean(), len(changed), mode=mode)
        if "test_acc" in ok.columns and ok["arm"].notna().any() if "arm" in ok.columns else False:
            test = pd.to_numeric(ok["test_acc"], errors="coerce")
            steps = ok.assign(test=test).sort_values(["dataset", "seed", "round"])
            change = steps.groupby(["dataset", "seed"])["test"].diff().abs()
            add("max_per_slice_test_change", change.max(), change.notna().sum(), mode=mode)
        if "kept" in ok.columns and ok["kept"].notna().any():
            kept = pd.to_numeric(ok["kept"], errors="coerce").dropna()
            add("reverted_slices_share", 1.0 - kept.mean(), len(kept), mode=mode)
            arms = ok["arm"].astype(str)
            for arm in ("allocate", "posttrain"):
                for round_, part in ok.groupby("round"):
                    share = part["arm"].astype(str).eq(arm).mean()
                    add(f"arm_share_{arm}", share, len(part), mode=mode, round_=int(round_))
            del arms
    failed = pd.concat([f[f["status"].ne("ok")].assign(mode=m) for m, f in frames.items()], ignore_index=True)
    for mode, part in failed.groupby("mode"):
        add("failed_cells", len(part), len(part), mode=mode)
    return pd.DataFrame(rows)


def schedule_rows(frame: pd.DataFrame, dataset: str, seed: int) -> pd.DataFrame:
    """The per-slice rows of one scheduled cell: slice, arm, reference accuracy, return, test, kept."""
    part = frame[frame["dataset"].eq(dataset) & frame["seed"].eq(seed) & frame["status"].eq("ok")]
    columns = [c for c in ("round", "arm", "chosen_policy", "ref_acc", "reward", "test_acc", "kept",
                           "wall_seconds") if c in part.columns]
    return part.sort_values("round")[columns].reset_index(drop=True)


def round_rows(frame: pd.DataFrame, dataset: str, seed: int) -> pd.DataFrame:
    """The per-round rows of one alternating cell: round, adopted policy, reference accuracy, replaced."""
    part = frame[frame["dataset"].eq(dataset) & frame["seed"].eq(seed) & frame["status"].eq("ok")]
    columns = [c for c in ("round", "chosen_policy", "ref_acc", "adopted", "wall_seconds") if c in part.columns]
    return part.sort_values("round")[columns].reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="F4 closed-loop summary.")
    parser.add_argument("--raw", nargs="+", required=True, help="mode=path pairs, modes " + ", ".join(MODES))
    parser.add_argument("--out", required=True)
    parser.add_argument("--schedule_cell", nargs=2, metavar=("DATASET", "SEED"),
                        help="write the per-slice rows of this scheduled cell next to --out")
    parser.add_argument("--round_cell", nargs=2, metavar=("DATASET", "SEED"),
                        help="write the per-round rows of this alternating cell next to --out")
    args = parser.parse_args()
    frames = {}
    for pair in args.raw:
        mode, path = pair.split("=", 1)
        assert mode in MODES, f"unknown mode {mode!r}"
        frames[mode] = pd.read_csv(path)
    table = summarise(frames)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table[table["dataset"].eq("") & table["round"].eq("")].to_string(index=False))
    if args.schedule_cell and "scheduled" in frames:
        rows = schedule_rows(frames["scheduled"], args.schedule_cell[0], int(args.schedule_cell[1]))
        target = Path(args.out).with_name(Path(args.out).stem + "_schedule.csv")
        rows.to_csv(target, index=False)
        print(rows.to_string(index=False))
    if args.round_cell and "alternating" in frames:
        rows = round_rows(frames["alternating"], args.round_cell[0], int(args.round_cell[1]))
        target = Path(args.out).with_name(Path(args.out).stem + "_rounds.csv")
        rows.to_csv(target, index=False)
        print(rows.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
