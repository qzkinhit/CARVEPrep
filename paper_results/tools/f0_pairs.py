"""Rank pairs of quality measures by how well they predict accuracy across sampled allocations."""
from __future__ import annotations

import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AXES = ["cell_purity", "label_purity", "residual_error_mass", "residual_error_mass_all", "witness_reach",
        "sample_retention", "variance_retention", "ess_ratio", "class_balance", "retained_signal",
        "prior_mass_retained", "harm_removed", "collateral"]
FEATURES = {"tax": 11, "adult": 14, "flights": 6, "hospitals": 18, "breast_cancer": 9}


def r2(x, y, acc):
    X = np.c_[x, y, x * y, x ** 2, y ** 2, np.ones_like(x)]
    beta, *_ = np.linalg.lstsq(X, acc, rcond=None)
    pred = X @ beta
    return 1.0 - ((acc - pred) ** 2).sum() / max(((acc - acc.mean()) ** 2).sum(), 1e-12)


def main() -> None:
    raw_dir, adm_path, out = sys.argv[1:4]
    adm = pd.read_csv(adm_path)
    rows = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "f0*_*.csv"))):
        frame = pd.read_csv(path)
        frame = frame[(frame.status == "ok")].copy()
        if len(frame) == 0:
            continue
        if "residual_error_mass_all" not in frame.columns:
            k = FEATURES.get(frame.dataset.iloc[0], 10)
            frame["residual_error_mass_all"] = (frame.residual_error_mass * k
                                                + (1 - frame.label_purity) * frame.sample_retention) / (k + 1)
        sampled = frame[frame.strategy == "sampled"]
        if len(sampled) < 100:
            continue
        name = os.path.basename(path)
        verdict = adm[adm.source == name].set_index(["axis_x", "axis_y"]).admissible.to_dict()
        for a, b in itertools.combinations(AXES, 2):
            x, y, acc = sampled[a].to_numpy(float), sampled[b].to_numpy(float), sampled.accuracy.to_numpy(float)
            if np.std(x) < 1e-9 or np.std(y) < 1e-9:
                continue
            rows.append({"file": name, "dataset": sampled.dataset.iloc[0], "rho": sampled.rho.iloc[0],
                         "stage": sampled.stage.iloc[0], "axis_x": a, "axis_y": b, "n": len(sampled),
                         "r2": r2(x, y, acc), "rho_x": spearmanr(x, acc).correlation,
                         "rho_y": spearmanr(y, acc).correlation,
                         "admissible": verdict.get((a, b), verdict.get((b, a), np.nan))})
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    icl = table[table.stage == "icl"]
    screening = icl.groupby(['axis_x', 'axis_y']).agg(configurations=('file', 'nunique'),
                                                       allocations=('n', 'sum'), separated=('admissible', 'sum'))
    screening.to_csv(os.path.join(os.path.dirname(out), 'screening_counts.csv'))
    rank = (icl.groupby(["axis_x", "axis_y"]).agg(r2_mean=("r2", "mean"), r2_min=("r2", "min"),
                                                 files=("file", "nunique"), admissible_all=("admissible", "min"))
            .reset_index().sort_values("r2_mean", ascending=False))
    rank.to_csv(out.replace(".csv", "_rank.csv"), index=False)
    print(rank.head(15).round(3).to_string(index=False))
    chosen = rank[(rank.axis_x == "residual_error_mass_all") & (rank.axis_y == "ess_ratio")]
    print("chosen pair:", chosen.round(3).to_string(index=False))
    ft = table[table.stage == "finetune"]
    if len(ft):
        print("finetune stage, chosen pair:", ft[(ft.axis_x == "residual_error_mass_all") & (ft.axis_y == "ess_ratio")][["dataset", "r2", "rho_x", "rho_y"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
