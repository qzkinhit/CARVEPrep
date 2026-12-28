"""Compare preparation strategies across injected error rates for Figure 3."""
from __future__ import annotations

import argparse
import time
import json
from pathlib import Path

import numpy as np

from carveprep.utils.metrics import repair_quality
from posttrain.tabpfn_lane.common import (DegenerateArm, majority_class_accuracy, STRATEGIES, StrategyContext, action_counts, build_split,
                                          error_spec, finetune_accuracy, hostable, icl_accuracy,
                                          inject_training)
from posttrain.tabpfn_lane.driver_io import (CONSUMERS, RowSink, add_common_args, build_config,
                                             failed_row, load_blob, make_adapter)

ERROR_TYPES = ("mixture", "label_noise", "fd_violation", "typo", "missing", "heavy_outlier")
RHO_ORDER = (0.0, 0.4, 0.2, 0.3, 0.5, 0.1)
DEFAULT_STRATEGIES = ("nofix", "prior_only", "structural_only", "carveprep", "clean")
FIELDS = ("dataset", "consumer", "error_type", "rho", "seed", "strategy", "test_acc", "n_rows",
          "n_repaired", "n_deleted", "n_downweighted", "wall_seconds", "chosen_policy", "status", "error", "balanced_acc", "cells_changed", "mis_rewrite_rate",
          "actual_cell_error_rate", "actual_record_error_rate", "actual_label_error_rate")
KEYS = ("dataset", "consumer", "error_type", "rho", "seed", "strategy")


def in_reading_order(values: list, priority: tuple) -> list:
    """Sort requested settings by display order and append unlisted settings."""
    rank = {value: index for index, value in enumerate(priority)}
    return sorted(values, key=lambda value: rank.get(value, len(priority)))


def consumer_accuracy(consumer: str, prepared, split, blob, cfg, adapter, diagnostics=None) -> float:
    """Score one prepared table on the clean held-out rows through the requested consumer end."""
    train_df, y, weight = prepared
    test = (split.test_X, split.test_y)
    if consumer == "support_set":
        return icl_accuracy(adapter, train_df, y, weight, test, diagnostics=diagnostics)
    reference = (split.reference_df[blob.feature_columns],
                 split.reference_df[blob.label_column].astype(str).to_numpy())
    return finetune_accuracy(train_df, y, weight, reference, test, cfg, diagnostics=diagnostics)


def main() -> int:
    """Sweep the F1 grid, appending one csv row per cell and resuming from what is on disk."""
    parser = argparse.ArgumentParser(description="F1 necessity slope over contamination rate.")
    add_common_args(parser, "f1_necessity_slope_raw.csv")
    parser.add_argument("--strategies", nargs="*", default=list(DEFAULT_STRATEGIES))
    parser.set_defaults(error_types=list(ERROR_TYPES), consumers=list(CONSUMERS))
    args = parser.parse_args()

    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("dataset", "error_type", "rho", "seed", "strategy", "consumer",
                                  "test_acc", "wall_seconds", "status"))
    for error_type in in_reading_order(args.error_types, ERROR_TYPES):
        for rho in in_reading_order(args.rhos, RHO_ORDER):
            for dataset in args.datasets:
                for seed in args.seeds:
                    cfg = build_config(args, seed)
                    if args.spectrum_fractions:
                        cfg = cfg.with_updates(extra={**cfg.extra, "spectrum_fractions": tuple(args.spectrum_fractions)})
                    adapter = make_adapter(cfg)
                    blob = load_blob(dataset, args, seed)
                    split = build_split(blob, seed, args.reference_rows)
                    spec = hostable(error_spec(error_type, rho), split.train_df, blob.fds)
                    if not spec:
                        continue
                    dirty, truth = inject_training(split, spec, seed, blob.fds, blob.label_column)
                    observed = {"actual_cell_error_rate": float(truth.mean()),
                                "actual_record_error_rate": float(truth.any(axis=1).mean()),
                                "actual_label_error_rate": float(truth[:, list(dirty.columns).index(blob.label_column)].mean())}
                    for strategy in args.strategies:
                        base = {"dataset": dataset, "error_type": error_type, "rho": rho,
                                "seed": seed, "strategy": strategy, "status": "ok", "error": "", **observed}
                        pending = [c for c in args.consumers if not sink.has(**base, consumer=c)]
                        if not pending:
                            continue
                        ctx = StrategyContext(blob, split, dirty, truth, cfg, adapter,
                                              args.cleaning_fraction)
                        started = time.perf_counter()
                        try:
                            prepared = STRATEGIES[strategy](ctx)
                        except Exception as exc:
                            for consumer in pending:
                                sink.write(failed_row({**base, "consumer": consumer}, exc))
                            continue
                        prepare_seconds = time.perf_counter() - started
                        counts = action_counts(dirty, prepared[0], prepared[2])
                        quality = repair_quality(split.train_df, dirty, prepared[0])
                        counts.update(cells_changed=quality["cells_changed"],
                                      mis_rewrite_rate=quality["mis_rewrite_rate"] if quality["cells_changed"] else float("nan"))
                        if args.artifacts_dir:
                            folder = Path(args.artifacts_dir) / dataset / error_type / f"rho{rho}" / f"seed{seed}" / strategy
                            folder.mkdir(parents=True, exist_ok=True)
                            (folder / "info.json").write_text(json.dumps({**base, **counts, **ctx.info,
                                "config": {k: v for k, v in vars(cfg).items() if k != "extra"},
                                "spectrum_fractions": cfg.extra.get("spectrum_fractions"),
                                "test_class_counts": {str(v): int((split.test_y == v).sum()) for v in np.unique(split.test_y)}}, default=str, indent=2))
                        for consumer in pending:
                            row = {**base, **counts, "consumer": consumer,
                                   "chosen_policy": ctx.info.get("chosen_policy", "")}
                            started = time.perf_counter()
                            diagnostics = {}
                            try:
                                row["test_acc"] = round(consumer_accuracy(consumer, prepared, split,
                                                                         blob, cfg, adapter, diagnostics), 4)
                            except DegenerateArm as exc:           # Insufficient training records.
                                row["test_acc"] = round(majority_class_accuracy(prepared[1][np.asarray(prepared[2]) > 0],
                                                                                split.test_y), 4)
                                row["status"], row["error"] = "degenerate", str(exc)
                                row["wall_seconds"] = round(prepare_seconds, 2)
                                sink.write(row)
                                continue
                            except Exception as exc:
                                sink.write(failed_row(row, exc))
                                continue
                            row["wall_seconds"] = round(prepare_seconds + time.perf_counter() - started, 2)
                            row.update(diagnostics)
                            sink.write(row)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
