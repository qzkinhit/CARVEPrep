"""Evaluate combinations of input tables, training rules and seeds."""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from posttrain.tabpfn_lane.common import (DegenerateArm, STRATEGIES, StrategyContext, action_counts, build_split,
                                          error_spec, finetune_accuracy, inject_training,
                                          majority_class_accuracy)
from posttrain.tabpfn_lane.driver_io import (ArtifactSink, RowSink, add_common_args, build_config,
                                             failed_row, load_blob, make_adapter)

DEPLOYED_RULE = {"epochs": 10, "lr": 1e-5, "lora": 0, "n_estimators": 1}
GRIDS = {
    # Include the deployed rule in every preset.
    "core": {"epochs": (5, 10, 20, 40), "lr": (1e-5, 3e-5, 1e-4), "lora": (0,), "n_estimators": (1,)},
    "wide": {"epochs": (5, 10, 20, 40), "lr": (1e-5, 3e-5, 1e-4), "lora": (0, 1), "n_estimators": (1,)},
    "full": {"epochs": (5, 10, 20, 40), "lr": (1e-5, 3e-5, 1e-4), "lora": (0, 1), "n_estimators": (1, 4)},
    "deployed": {"epochs": (10,), "lr": (1e-5,), "lora": (0,), "n_estimators": (1,)},
}
FIELDS = ("dataset", "seed", "error_type", "rho", "data_side", "rule", "epochs", "lr", "lora", "n_estimators",
          "train_seed", "ref_acc", "best_epoch", "test_acc", "train_seconds", "n_rows", "n_repaired",
          "n_deleted", "n_downweighted", "chosen_policy", "prepare_seconds", "status", "error", "tag")
KEYS = ("dataset", "seed", "error_type", "rho", "data_side", "rule", "train_seed", "tag")


def rule_name(rule: dict) -> str:
    """A stable identifier of a post-training rule, ``e10_lr1e-05_full_k1`` for the deployed one."""
    return (f"e{int(rule['epochs'])}_lr{float(rule['lr']):g}_{'lora' if int(rule['lora']) else 'full'}"
            f"_k{int(rule['n_estimators'])}")


def rules_of(grid: str) -> list[dict]:
    """Return the training rules for a preset in a fixed order."""
    axes = GRIDS[grid]
    names = ("epochs", "lr", "lora", "n_estimators")
    return [dict(zip(names, values)) for values in itertools.product(*(axes[name] for name in names))]


def load_prepared(root: Path, dataset: str, rho: float, seed: int, method: str):
    """A prepared table written by the equal-budget driver's artifact sink, or None when absent."""
    folder = root / dataset / f"rho{rho}" / f"seed{seed}" / method
    path = folder / "train.csv"
    if not path.exists():
        return None, {}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    labels = frame.pop("__label__").to_numpy()
    weights = frame.pop("__sample_weight__").astype(float).to_numpy()
    info = {}
    meta = folder / "info.json"
    if meta.exists():
        import json
        info = json.loads(meta.read_text())
    return (frame, labels, weights), info


def main() -> int:
    """Sweep data sides x rules x training seeds, one csv row per cell, resuming from disk."""
    parser = argparse.ArgumentParser(description="F6 joint data and model optimization grid.")
    add_common_args(parser, "f6_joint_raw.csv")
    parser.add_argument("--rho", type=float, default=0.4)
    parser.add_argument("--data_sides", nargs="*", default=["nofix", "carveprep"],
                        help="preparation strategies whose tables the rule grid is trained on")
    parser.add_argument("--grid", choices=sorted(GRIDS), default="core")
    parser.add_argument("--train_seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--prepared_root", default=None,
                        help="artifact root of an equal-budget run; a data side found there is loaded, not recomputed")
    parser.add_argument("--tag", default="")
    parser.set_defaults(rhos=None, error_types=["mixture"], consumers=["train_set"])
    args = parser.parse_args()
    rhos = args.rhos if args.rhos else [args.rho]
    rules = rules_of(args.grid)

    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("dataset", "seed", "data_side", "rule", "train_seed", "ref_acc", "test_acc",
                                  "train_seconds", "status"))
    artifacts = ArtifactSink(args.artifacts_dir) if args.artifacts_dir else None
    prepared_root = Path(args.prepared_root) if args.prepared_root else None
    for dataset in args.datasets:
        for seed in args.seeds:
            cfg = build_config(args, seed)
            if getattr(args, "spectrum_fractions", None):
                cfg = cfg.with_updates(extra={**cfg.extra, "spectrum_fractions": tuple(args.spectrum_fractions)})
            adapter = make_adapter(cfg)
            blob = load_blob(dataset, args, seed)
            split = build_split(blob, seed, args.reference_rows)
            reference = (split.reference_df[blob.feature_columns],
                         split.reference_df[blob.label_column].astype(str).to_numpy())
            test = (split.test_X, split.test_y)
            for error_type in args.error_types:
                for rho in rhos:
                    dirty, truth = inject_training(split, error_spec(error_type, rho), seed,
                                                   blob.fds, blob.label_column)
                    shared_scratch: dict = {}
                    for side in args.data_sides:
                        base = {"dataset": dataset, "seed": seed, "error_type": error_type, "rho": rho,
                                "data_side": side, "status": "ok", "error": "", "tag": args.tag}
                        pending = [(rule, ts) for rule in rules for ts in args.train_seeds
                                   if not sink.has(**base, rule=rule_name(rule), train_seed=ts)]
                        if not pending:
                            continue
                        ctx = StrategyContext(blob, split, dirty, truth, cfg, adapter, args.cleaning_fraction,
                                              scratch=shared_scratch)
                        prepared, info = (None, {})
                        if prepared_root is not None:
                            prepared, info = load_prepared(prepared_root, dataset, rho, seed, side)
                        started = time.perf_counter()
                        try:
                            if prepared is None:
                                prepared = STRATEGIES[side](ctx)
                                info = ctx.info
                            else:
                                # Match the loaded table to the injection seed and rate.
                                assert len(prepared[0]) == len(dirty), "prepared table does not match the pool"
                        except Exception as exc:
                            for rule, ts in pending:
                                sink.write(failed_row({**base, **rule, "rule": rule_name(rule),
                                                       "train_seed": ts}, exc))
                            continue
                        prepare_seconds = round(time.perf_counter() - started, 2)
                        counts = action_counts(dirty, prepared[0], prepared[2])
                        if artifacts is not None and prepared_root is None:
                            artifacts.write_cell({**base, **counts, "method": side,
                                                  "chosen_policy": info.get("chosen_policy", "")}, prepared, info)
                        for rule, ts in pending:
                            row = {**base, **rule, "rule": rule_name(rule), "train_seed": ts,
                                   "n_rows": counts["n_rows"], "n_repaired": counts["n_repaired"],
                                   "n_deleted": counts["n_deleted"], "n_downweighted": counts["n_downweighted"],
                                   "chosen_policy": info.get("chosen_policy", ""),
                                   "prepare_seconds": prepare_seconds}
                            rule_cfg = cfg.with_updates(finetune_epochs=int(rule["epochs"]),
                                                        finetune_lr=float(rule["lr"]),
                                                        finetune_n_estimators=int(rule["n_estimators"]))
                            diagnostics: dict = {}
                            try:
                                row["test_acc"] = round(finetune_accuracy(prepared[0], prepared[1], prepared[2],
                                                                          reference, test, rule_cfg,
                                                                          lora=bool(int(rule["lora"])),
                                                                          diagnostics=diagnostics,
                                                                          train_seed=ts), 4)
                            except DegenerateArm as exc:
                                row["test_acc"] = round(majority_class_accuracy(
                                    prepared[1][np.asarray(prepared[2]) > 0], split.test_y), 4)
                                row["status"], row["error"] = "degenerate", str(exc)
                                sink.write(row)
                                continue
                            except Exception as exc:
                                sink.write(failed_row(row, exc))
                                continue
                            row["ref_acc"] = round(diagnostics.get("ref_acc", float("nan")), 4)
                            row["best_epoch"] = diagnostics.get("best_epoch", "")
                            row["train_seconds"] = diagnostics.get("train_seconds", "")
                            sink.write(row)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
