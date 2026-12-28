"""Measure cell, label and record error rates for each training-pool corruption recipe."""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from posttrain.tabpfn_lane.common import build_split, error_spec, inject_training  # noqa: E402
from tools.dataset_io import load_dataset  # noqa: E402

TABLES = ["adult", "beers", "breast_cancer", "flights", "hospitals", "tax"]
RECIPES = {"feat": "heavy_outlier+unit_inconsistency+cross_column_dependency",
           "pair": "label_pairflip",
           "both": "heavy_outlier+unit_inconsistency+cross_column_dependency+label_pairflip",
           "mixture": "mixture"}
KEYS = ("n_rows", "n_feature_cells", "feature_cells_changed", "cell_err_rate", "label_err_rate", "records_touched",
        "cells_per_family", "families_unhostable", "columns_touched")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", nargs="*", default=TABLES)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rho", type=float, default=0.4)
    ap.add_argument("--recipe", nargs="*", default=None, help="NAME=RECIPE items, default the four recipes above")
    ap.add_argument("--max_rows", type=int, default=2000)
    ap.add_argument("--reference_rows", type=int, default=500)
    args = ap.parse_args()
    recipes = dict(item.split("=", 1) for item in args.recipe) if args.recipe else RECIPES
    with open(args.out, "w") as handle:
        for table in args.tables:
            for seed in args.seeds:
                blob = load_dataset(table, max_rows=args.max_rows, seed=seed)
                split = build_split(blob, seed, args.reference_rows)
                for key, recipe in recipes.items():
                    stats: dict = {}
                    inject_training(split, error_spec(recipe, args.rho), seed, blob.fds, blob.label_column, stats=stats)
                    line = json.dumps({"table": table, "seed": seed, "setting": key, "recipe": recipe,
                                       **{k: stats.get(k) for k in KEYS}})
                    handle.write(line + "\n")
                    print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
