"""Compare preparation methods on shared tabular splits and evaluate their downstream accuracy."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from carveprep.utils.metrics import repair_quality
from posttrain.tabpfn_lane.baselines import DEFAULT_BASELINES, run_baseline
from posttrain.tabpfn_lane.common import (DegenerateArm, majority_class_accuracy, STRATEGIES, StrategyContext, action_counts, build_split,
                                          error_spec, finetune_accuracy, icl_accuracy, inject_training,
                                          training_reference)
from posttrain.tabpfn_lane.common import MAIN_BASELINES, native_training, noisy_reference
from posttrain.tabpfn_lane.driver_io import (ArtifactSink, RowSink, add_common_args, build_config, cfg_overrides,
                                             failed_row, load_blob, make_adapter)
from posttrain.tabpfn_lane.reference_subsample import (APPENDED_STRATEGIES, append_reference, plus_ref_name,
                                                       ref_only_prepared, subsample_reference, with_reference)

INTERNAL_METHODS = ("nofix", "repairall", "deleteall", "downweightall", "random_delete",
                    "prior_only", "structural_only", "carveprep", "carveprep_topk")
DEFAULT_METHODS = INTERNAL_METHODS + DEFAULT_BASELINES
FIELDS = ("dataset", "consumer", "error_type", "rho", "seed", "method", "test_acc", "n_rows",
          "n_repaired", "n_deleted", "n_downweighted", "n_acted", "cells_changed", "mis_rewrite_rate",
          "n_gt_records", "wall_seconds", "chosen_policy", "status", "error",
          "train_seed", "ref_acc", "best_epoch", "n_repair_downweighted", "tag")
KEYS = ("dataset", "consumer", "error_type", "rho", "seed", "method", "train_seed", "tag")
# Extra columns of --extended_logging, appended after the standard columns.
EXTENDED_FIELDS = ("balanced_acc", "macro_f1", "n_test", "n_ref_used", "probe_runs", "prep_seconds", "train_seconds")
CARVEPREP_ARMS = ("carveprep", "carveprep_topk")
# Include switch-specific fields when the corresponding settings are active.
SWITCH_FIELDS = ("cell_err_rate", "label_err_rate", "ref_cell_err_rate", "ref_label_err_rate", "inject_detail",
                 "n_candidates", "finalists")
SWITCH_CFG_KEYS = ("candidate_pool", "adoption_finalists", "adoption_stage", "value_inject_families",
                   "external_repair_sources", "external_repair_capped")


def adoption_record(trace: dict) -> tuple[dict, dict]:
    """Extract finalist reference accuracies and per-record scores for the adoption report."""
    finetune = trace.get("finetune") or {}
    screen = trace.get("screen") or {}
    runs: dict = {}
    arrays: dict = {}
    for name, detail in (finetune.get("details") or {}).items():
        detail = detail or {}
        entry = {"seeds": [int(s) for s in detail.get("seeds", [])],
                 "run_ref_acc": [round(float(np.mean(r)), 6) for r in detail.get("runs", [])]}
        if detail.get("reason"):
            entry["reason"] = str(detail["reason"])
        runs[name] = entry
        if detail.get("runs"):
            arrays[f"finetune_runs::{name}"] = np.vstack(detail["runs"]).astype(np.float32)
    for stage_name, stage in (("screen", screen), ("finetune", finetune)):
        for name, rows in (stage.get("row_scores") or {}).items():
            if rows is not None:
                arrays[f"{stage_name}_rows::{name}"] = np.asarray(rows, dtype=np.float32)
    record = {"finalists": list(trace.get("finalists", [])), "adopted": trace.get("chosen"),
              "finetune_runs": runs,
              "probe_runs": int(sum(len(v["run_ref_acc"]) for v in runs.values())),
              "adoption_seconds": {k: round(float(v), 2) for k, v in (trace.get("seconds") or {}).items()}}
    if trace.get("reference_index") is not None:
        arrays["reference_index"] = np.asarray(trace["reference_index"], dtype=np.int64)
    return record, arrays


def macro_f1_of(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 over the classes present in the truth or the predictions."""
    from sklearn.metrics import f1_score
    return float(f1_score(np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str), average="macro"))


def prepare(method: str, ctx: StrategyContext, sub=None):
    """Run the selected preparation strategy or baseline."""
    if method in APPENDED_STRATEGIES:                  # arms that train on the clean ref_fit records
        if method == "ref_only":
            return ref_only_prepared(sub.ref_fit, ctx.blob.label_column)
        return append_reference(prepare(APPENDED_STRATEGIES[method], ctx), sub.ref_fit, ctx.blob.label_column)
    if method in STRATEGIES:
        return STRATEGIES[method](ctx)
    return run_baseline(method, ctx)


def consumer_accuracy(consumer: str, prepared, split, blob, cfg, adapter, train_seed: int | None = None,
                      diagnostics: dict | None = None) -> float:
    """Score a prepared table on the clean held-out rows through the requested consumer end."""
    train_df, y, weight = prepared
    test = (split.test_X, split.test_y)
    if consumer == "support_set":
        return icl_accuracy(adapter, train_df, y, weight, test, diagnostics=diagnostics)
    frame = training_reference(split, cfg)
    reference = (frame[blob.feature_columns], frame[blob.label_column].astype(str).to_numpy())
    return finetune_accuracy(train_df, y, weight, reference, test, cfg, diagnostics=diagnostics,
                             train_seed=train_seed)


def build_parser() -> argparse.ArgumentParser:
    """The command line of the driver."""
    parser = argparse.ArgumentParser(description="F2 equal-budget main comparison.")
    add_common_args(parser, "f2_equal_budget_raw.csv")
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    parser.add_argument("--rho", type=float, default=0.2, help="contamination of the mixture injection")
    parser.add_argument("--train_seeds", nargs="*", type=int, default=None,
                        help="seeds of the final post-training run, one row each; the data seed when unset")
    parser.add_argument("--tag", default="",
                        help="free label written into every row and part of the cell key, so one csv can hold "
                             "several configurations of the same grid")
    parser.add_argument("--extended_logging", action="store_true",
                        help="extra csv columns (balanced accuracy, macro F1, sizes, preparation and training "
                             "seconds, short post-training runs), per-record test predictions under the artifact "
                             "folder and the finalists' per-run reference accuracies")
    parser.add_argument("--reference_subsample", type=int, default=None, metavar="N",
                        help="replace the reference frame by a nested, class-interleaved subset of N records "
                             "(0 or N >= the frame keeps the whole frame); appended arms and ref_only stop on ref_stop")
    parser.add_argument("--append_reference", action="store_true",
                        help="also report <method>_plus_ref, the prepared table plus the subset's ref_fit "
                             "part at weight one, early-stopped on its ref_stop part")
    parser.add_argument("--absorb_cached", nargs="*", default=None, metavar="ROOT",
                        help="artifact roots holding this cell's cached baseline tables, which enter the "
                             "candidate spectrum as bl_<method>")
    parser.add_argument("--absorb_cached_methods", nargs="*", default=list(MAIN_BASELINES),
                        help="the cached methods read, default the fourteen baselines of the main table")
    parser.add_argument("--native_dirty", action="store_true",
                        help="the training pool is the released dirty version of its records, no injection")
    parser.add_argument("--reference_noise", type=float, default=None, metavar="R",
                        help="inject the mixture families at rate R into the shared reference frame")
    parser.add_argument("--inject_stats", action="store_true",
                        help="report the actual cell and label error rates of the contaminated pool")
    parser.set_defaults(rhos=None, error_types=["mixture"], consumers=["train_set"])
    return parser


def main() -> int:
    """Sweep the F2 grid, appending one csv row per cell and resuming from what is on disk."""
    args = build_parser().parse_args()
    rhos = args.rhos if args.rhos else [args.rho]
    fields = FIELDS + EXTENDED_FIELDS if args.extended_logging else FIELDS
    switch_in_use = bool(args.absorb_cached or args.native_dirty or args.reference_noise is not None
                         or args.inject_stats or set(cfg_overrides(args)) & set(SWITCH_CFG_KEYS))
    if switch_in_use:
        fields = fields + SWITCH_FIELDS
    if args.native_dirty:
        args.error_types = ["native"]

    sink = RowSink(args.out, fields, KEYS,
                   report_fields=("dataset", "rho", "seed", "method", "consumer", "test_acc",
                                  "mis_rewrite_rate", "wall_seconds", "status"))
    artifacts = ArtifactSink(args.artifacts_dir) if args.artifacts_dir else None
    for dataset in args.datasets:
        for seed in args.seeds:
            cfg = build_config(args, seed)
            if getattr(args, "spectrum_fractions", None):
                cfg = cfg.with_updates(extra={**cfg.extra,
                                              "spectrum_fractions": tuple(args.spectrum_fractions)})
            if getattr(args, "absorb", None):
                cfg = cfg.with_updates(extra={**cfg.extra,
                                              "absorb_baselines": tuple(args.absorb)})
            adapter = make_adapter(cfg)
            blob = load_blob(dataset, args, seed)
            split = build_split(blob, seed, args.reference_rows)
            sub = None
            if (args.reference_subsample is not None or args.append_reference
                    or any(m in APPENDED_STRATEGIES for m in args.methods)):
                sub = subsample_reference(split.reference_df, blob.label_column,
                                          args.reference_subsample or 0, seed)
                if args.reference_subsample is not None:
                    split = with_reference(split, sub.frame)
                print(f"reference subsample: n={sub.n} of {sub.n_full}, ref_fit={len(sub.ref_fit)}, "
                      f"ref_stop={len(sub.ref_stop)}, classes missing from ref_fit={list(sub.missing)}", flush=True)
            ref_stats: dict = {}
            if args.reference_noise is not None:
                split = noisy_reference(split, args.reference_noise, seed, blob.fds, blob.label_column,
                                        stats=ref_stats)
                print(f"reference noise r={args.reference_noise}: cell_err_rate={ref_stats.get('cell_err_rate')} "
                      f"label_err_rate={ref_stats.get('label_err_rate')}", flush=True)
            for error_type in args.error_types:
                for rho in rhos:
                    inj_stats: dict | None = {} if switch_in_use else None
                    if args.native_dirty:
                        dirty, truth = native_training(blob, split, seed, args.reference_rows, stats=inj_stats)
                    else:
                        dirty, truth = inject_training(split, error_spec(error_type, rho), seed,
                                                       blob.fds, blob.label_column, stats=inj_stats)
                    if inj_stats:
                        print(f"injection {error_type}: cell_err_rate={inj_stats.get('cell_err_rate')} "
                              f"label_err_rate={inj_stats.get('label_err_rate')} "
                              f"per_family={inj_stats.get('cells_per_family')} "
                              f"unhostable={inj_stats.get('families_unhostable')}", flush=True)
                    shared_scratch: dict = {}      # Share cached evidence and action values across methods within this cell.
                    train_seeds = args.train_seeds if args.train_seeds else [seed]
                    for method in args.methods:
                        base = {"dataset": dataset, "error_type": error_type, "rho": rho, "seed": seed,
                                "method": method, "status": "ok", "error": "", "tag": args.tag}
                        # Include the variant with appended reference records when requested.
                        names = [method] + ([plus_ref_name(method)] if (args.append_reference
                                                                         and method not in APPENDED_STRATEGIES) else [])
                        pending_runs = {name: [(c, ts) for c in args.consumers for ts in train_seeds
                                       if not sink.has(**{**base, "method": name}, consumer=c, train_seed=ts)]
                                for name in names}
                        pending = sorted({p for v in pending_runs.values() for p in v})
                        if not pending:
                            continue
                        uses_fit = {name: (name != method or method in APPENDED_STRATEGIES) for name in names}
                        if sub is not None and sub.missing and all(uses_fit.values()):
                            for name in names:
                                for consumer, ts in pending_runs[name]:
                                    sink.write({**base, "method": name, "consumer": consumer, "train_seed": ts,
                                                "status": "skipped",
                                                "error": (f"ref_fit of {sub.n} records lacks classes "
                                                          f"{list(sub.missing)}")})
                            continue
                        trace = {} if (args.extended_logging and method in CARVEPREP_ARMS) else None
                        cell_cfg = (cfg if trace is None
                                    else cfg.with_updates(extra={**cfg.extra, "adoption_trace": trace}))
                        if args.absorb_cached:
                            cell_cfg = cell_cfg.with_updates(extra={**cell_cfg.extra, "absorb_cached": {
                                "roots": list(args.absorb_cached), "methods": list(args.absorb_cached_methods),
                                "key": {"dataset": dataset, "rho": rho, "seed": seed}}})
                        ctx = StrategyContext(blob, split, dirty, truth, cell_cfg, adapter,
                                              args.cleaning_fraction, scratch=shared_scratch)
                        if switch_in_use:
                            ctx.info["injection_stats"] = inj_stats
                            if ref_stats:
                                ctx.info["reference_noise_stats"] = {**ref_stats, "rate": args.reference_noise}
                        started = time.perf_counter()
                        try:
                            prepared = prepare(method, ctx, sub)
                        except ImportError as exc:
                            for name in names:
                                for consumer, ts in pending_runs[name]:
                                    sink.write({**base, "method": name, "consumer": consumer, "train_seed": ts,
                                                "status": "skipped", "error": f"{type(exc).__name__}: {exc}"})
                            continue
                        except Exception as exc:
                            for name in names:
                                for consumer, ts in pending_runs[name]:
                                    sink.write(failed_row({**base, "method": name, "consumer": consumer,
                                                           "train_seed": ts}, exc))
                            continue
                        prepare_seconds = time.perf_counter() - started
                        try:
                            # Compute positional cell metrics on row-aligned tables.
                            if method == "ref_only":
                                quality = {"mis_rewrite_rate": float("nan")}
                                counts = {"n_rows": int(len(prepared[0])), "n_repaired": 0, "n_deleted": 0,
                                          "n_downweighted": 0, "n_acted": 0, "cells_changed": 0}
                            elif method in APPENDED_STRATEGIES:   # counts of the pool part, ref_fit excluded
                                n_pool = len(prepared[0]) - len(sub.ref_fit)
                                pool = (prepared[0].iloc[:n_pool].reset_index(drop=True),
                                        prepared[1][:n_pool], np.asarray(prepared[2])[:n_pool])
                                quality = repair_quality(split.train_df, dirty, pool[0])
                                counts = action_counts(dirty, pool[0], pool[2])
                            elif len(prepared[0]) == len(dirty):
                                quality = repair_quality(split.train_df, dirty, prepared[0])
                                counts = action_counts(dirty, prepared[0], prepared[2])
                            else:
                                dropped = len(dirty) - len(prepared[0])
                                quality = {"mis_rewrite_rate": float("nan")}
                                counts = {"n_repaired": 0, "n_deleted": dropped, "n_downweighted": 0,
                                          "n_acted": dropped, "cells_changed": 0}
                        except Exception as exc:
                            for name in names:
                                for consumer, ts in pending_runs[name]:
                                    sink.write(failed_row({**base, "method": name, "consumer": consumer,
                                                           "train_seed": ts}, exc))
                            continue
                        probe_runs = 0
                        if trace:
                            try:
                                record, arrays = adoption_record(trace)
                                probe_runs = record["probe_runs"]
                                ctx.info["adoption_record"] = record
                                ctx.info["_adoption_arrays"] = arrays
                            except Exception as exc:
                                ctx.info["adoption_record_error"] = f"{type(exc).__name__}: {exc}"
                                probe_runs = ""
                            trace.clear()                      # Release candidate tables after recording their scores.
                        for name in names:
                            if not pending_runs[name]:
                                continue
                            if uses_fit[name] and sub is not None and sub.missing:
                                for consumer, ts in pending_runs[name]:
                                    sink.write({**base, "method": name, "consumer": consumer, "train_seed": ts,
                                                "status": "skipped",
                                                "error": (f"ref_fit of {sub.n} records lacks classes "
                                                          f"{list(sub.missing)}")})
                                continue
                            # Train appended variants with ref_fit and use ref_stop for early stopping.
                            variant = (append_reference(prepared, sub.ref_fit, blob.label_column)
                                       if (name != method) else prepared)
                            train_split = with_reference(split, sub.ref_stop) if uses_fit[name] else split
                            folder = None
                            if artifacts is not None:
                                folder = artifacts.write_cell({**base, **counts, "method": name,
                                                               "chosen_policy": ctx.info.get("chosen_policy", "")},
                                                              variant, ctx.info)
                            for consumer, ts in pending_runs[name]:
                                row = {**base, **counts, "method": name, "consumer": consumer, "train_seed": ts,
                                       "mis_rewrite_rate": round(quality["mis_rewrite_rate"], 4),
                                       "chosen_policy": ctx.info.get("chosen_policy", ""),
                                       "n_repair_downweighted": ctx.info.get("n_repair_downweighted", 0)}
                                diagnostics: dict = {"_want_predictions": True} if args.extended_logging else {}
                                if switch_in_use:
                                    pool_report = ctx.info.get("pool_report") or {}
                                    record = ctx.info.get("adoption_record") or {}
                                    row.update({"cell_err_rate": (inj_stats or {}).get("cell_err_rate", ""),
                                                "label_err_rate": (inj_stats or {}).get("label_err_rate", ""),
                                                "ref_cell_err_rate": ref_stats.get("cell_err_rate", ""),
                                                "ref_label_err_rate": ref_stats.get("label_err_rate", ""),
                                                "inject_detail": json.dumps({k: (inj_stats or {}).get(k) for k in (
                                                    "cells_per_family", "families_requested", "families_unhostable",
                                                    "feature_cells_changed", "n_feature_cells", "records_touched",
                                                    "raw_string_cells_differing")},
                                                    sort_keys=True) if inj_stats else "",
                                                "n_candidates": pool_report.get("n_candidates", ""),
                                                "finalists": "|".join(record.get("finalists", []))})
                                if args.extended_logging:
                                    row.update({"n_test": int(len(split.test_y)),
                                                "n_ref_used": int(sub.n if sub is not None
                                                                  else len(split.reference_df)),
                                                "probe_runs": probe_runs,
                                                "prep_seconds": round(prepare_seconds, 2)})
                                started = time.perf_counter()
                                try:
                                    row["test_acc"] = round(consumer_accuracy(consumer, variant, train_split,
                                                                             blob, cfg, adapter, ts, diagnostics), 4)
                                    row["ref_acc"] = round(diagnostics.get("ref_acc", float("nan")), 4)
                                    row["best_epoch"] = diagnostics.get("best_epoch", "")
                                except DegenerateArm as exc:           # Insufficient training records.
                                    survivors = variant[1][np.asarray(variant[2]) > 0]
                                    row["test_acc"] = round(majority_class_accuracy(survivors, split.test_y), 4)
                                    row["status"], row["error"] = "degenerate", str(exc)
                                    row["wall_seconds"] = round(prepare_seconds, 2)
                                    sink.write(row)
                                    continue
                                except Exception as exc:
                                    sink.write(failed_row(row, exc))
                                    continue
                                row["wall_seconds"] = round(prepare_seconds + time.perf_counter() - started, 2)
                                if args.extended_logging:
                                    row["train_seconds"] = round(time.perf_counter() - started, 2)
                                    row["balanced_acc"] = round(diagnostics.get("balanced_acc", float("nan")), 4)
                                    predictions = diagnostics.get("_predictions")
                                    if predictions is not None:
                                        row["macro_f1"] = round(macro_f1_of(predictions["y_true"],
                                                                            predictions["y_pred"]), 4)
                                        if folder is not None:
                                            np.savez_compressed(folder / f"pred_ts{ts}.npz", **predictions)
                                sink.write(row)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
