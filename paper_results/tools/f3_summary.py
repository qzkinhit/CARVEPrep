"""Summarize detection recall by dependency and median group size."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def main() -> None:
    raw = pd.read_csv(sys.argv[1])
    ok = raw[raw.status == "ok"]
    wide = (ok.pivot_table(index=["dataset", "fd"], columns="arm", values="recall_at_budget", aggfunc="mean")
            .reset_index())
    meta = ok.groupby(["dataset", "fd"]).agg(cond_entropy_nats=("cond_entropy_nats", "mean"),
                                             median_group_size=("median_group_size", "mean"),
                                             seeds=("seed", "nunique")).reset_index()
    table = wide.merge(meta, on=["dataset", "fd"])
    if {"structural", "label_loss"} <= set(table.columns):
        table["gap_structural_minus_label"] = table.structural - table.label_loss
    output = Path(sys.argv[2])
    table.to_csv(output, index=False)
    arms = sorted(ok.arm.unique())
    grouped = table.groupby(table.median_group_size.gt(1).rename('above_one'))
    summary = grouped[arms].mean()
    summary.insert(0, 'dependencies', grouped.size())
    if 'gap_structural_minus_label' in table:
        summary['min_structural'] = grouped.structural.min()
        summary['max_label_loss'] = grouped.label_loss.max()
        correlation = spearmanr(table.median_group_size, table.gap_structural_minus_label).statistic
        print('Spearman correlation of group size and structural advantage:', correlation)
    summary.to_csv(output.with_name(output.stem + '_groups.csv'))
    print(summary.to_string())


if __name__ == "__main__":
    main()
