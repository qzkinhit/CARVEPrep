"""Compare action menus, evidence signals, repair rules and adoption probes."""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from carveprep.config import AdoptionRule
from carveprep.core.allocation.record_allocator import allocate_records
from carveprep.core.signals.prior_score import record_prior
from carveprep.utils.metrics import repair_quality
from carveprep.utils.normalize import normalize_to_01
from posttrain.tabpfn_lane.common import (DegenerateArm, majority_class_accuracy, StrategyContext, _run_carveprep, _triple, action_counts, build_split,
                                          error_spec, finetune_accuracy, fm_scorer_of, icl_accuracy,
                                          inject_training, run_carveprep, run_repairall,
                                          structural_only_evidence)
from posttrain.tabpfn_lane.driver_io import (RowSink, add_common_args, build_config, failed_row,
                                             load_blob, make_adapter)

VARIANTS = ("four_actions", "value_rule", "two_actions", "no_gate", "prior_only_signal",
            "structural_only_signal", "cell_level", "lora_mlp", "certified_adoption", "evidence_rule",
            "proxy_probe", "one_stage")
FIELDS = ("dataset", "consumer", "error_type", "rho", "seed", "variant", "test_acc", "n_rows",
          "n_repaired", "n_deleted", "n_downweighted", "n_acted", "cells_changed", "mis_rewrite_rate",
          "wall_seconds", "chosen_policy", "status", "error", "train_seed", "ref_acc", "best_epoch", "tag",
          "n_repair_downweighted")
KEYS = ("dataset", "consumer", "error_type", "rho", "seed", "variant", "train_seed", "tag")


def variant_value_rule(ctx: StrategyContext):
    """Use predicted action values for allocation."""
    from posttrain.tabpfn_lane.common import _run_carveprep
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               action_rule="value"))


def variant_value_rule_influence_state(ctx: StrategyContext):
    """Add the influence deficit to the state used by the action-value estimator."""
    from posttrain.tabpfn_lane.common import _run_carveprep
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               action_rule="value", state_influence=True))


def variant_two_actions(ctx: StrategyContext):
    """Run selection independently and keep only that run's deletions, with unit weights on the other input rows."""
    _, _, weight = run_carveprep(ctx)
    return _triple(ctx.dirty, ctx.blob.label_column, (np.asarray(weight, dtype=float) > 0).astype(float))


def variant_no_gate(ctx: StrategyContext):
    """Write every proposed value from the structural channels."""
    evidence = structural_only_evidence(ctx)
    frame = ctx.dirty.copy().astype(object)
    for r, c in np.argwhere(evidence.candidate != None):        # noqa: E711
        frame.iat[int(r), int(c)] = evidence.candidate[int(r), int(c)]
    return _triple(frame, ctx.blob.label_column, np.ones(len(frame)))


def variant_evidence_rule(ctx: StrategyContext):
    """Use the evidence rule instead of learned action values when building record-wise candidates."""
    return _run_carveprep(ctx, ctx.cfg.with_updates(action_rule="evidence",
                                               cleaning_fractions=(ctx.cleaning_fraction,)))


def _single_signal(ctx: StrategyContext, score: np.ndarray):
    """Allocate actions using one normalized ranking signal."""
    evidence = structural_only_evidence(ctx)
    allocation = allocate_records(ctx.dirty, evidence, normalize_to_01(score), ctx.cleaning_fraction,
                                  ctx.cfg, ctx.blob.fds)
    ctx.info.update(allocation.counts())
    return _triple(allocation.repaired, ctx.blob.label_column, allocation.sample_weight)


def variant_prior_only_signal(ctx: StrategyContext):
    """Rank records by the label-conditional prior alone, then allocate the four actions."""
    score = record_prior(ctx.dirty[ctx.blob.feature_columns],
                         ctx.dirty[ctx.blob.label_column].astype(str).to_numpy(), ctx.cfg.prior_backend,
                         ctx.cfg.prior_k_folds, ctx.cfg.seed, ctx.cfg.device,
                         fm_scorer_of(ctx.adapter, ctx.cfg))
    return _single_signal(ctx, score)


def variant_structural_only_signal(ctx: StrategyContext):
    """Rank records by structural evidence alone, then allocate the four actions."""
    return _single_signal(ctx, structural_only_evidence(ctx).structural_evidence.sum(axis=1))


def variant_label_after_repair(ctx: StrategyContext):
    """Test the labels on features with validated repairs."""
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               label_after_repair=True))


def variant_repair_downweight(ctx: StrategyContext):
    """A repaired record that still carries an unresolved suspect cell keeps a weight below one."""
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               repair_downweight=True))


def variant_order_only_adoption(ctx: StrategyContext):
    """Use the in-context scores to order candidates for post-training."""
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               adoption_order_only=True))


def variant_repair_free_budget(ctx: StrategyContext):
    """Apply validated repairs outside the deletion and downweighting budget."""
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               repair_free_budget=True))


def variant_label_after_repair_free(ctx: StrategyContext):
    """Test labels on repaired features and exclude repairs from the record budget."""
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               label_after_repair=True, repair_free_budget=True))


def variant_proxy_probe(ctx: StrategyContext):
    """Compare candidate preparations using the logistic proxy."""
    from dataclasses import replace
    return _run_carveprep(replace(ctx, consumer=None),
                     ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,), adoption_probe="proxy"))


def variant_one_stage(ctx: StrategyContext):
    """Select the preparation by in-context scores."""
    from dataclasses import replace
    return _run_carveprep(replace(ctx, consumer=None),
                     ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,), adoption_probe="icl"))


def _deployed_allocation(ctx: StrategyContext, menu: str = "full"):
    """Allocate actions under one menu at the specified record budget."""
    from carveprep.core.ranking.lexicographic_rank import record_rank
    from posttrain.tabpfn_lane.common import _carveprep_prefix, training_blob
    key = f"deployed_allocation:{menu}"
    if key not in ctx.scratch:
        blob = training_blob(ctx)
        evidence, cfg = _carveprep_prefix(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,)), blob)
        score = record_rank(evidence, cfg)
        fds = evidence.dependencies if evidence.dependencies is not None else list(blob.fds)
        ctx.scratch[key] = allocate_records(ctx.dirty, evidence, score, ctx.cleaning_fraction,
                                            cfg.with_updates(action_menu=menu), fds,
                                            cfg.extra.get("action_values"))
    return ctx.scratch[key]


def _fixed_menu(ctx: StrategyContext, menu: str):
    """Return the allocation for a fixed action menu."""
    allocation = _deployed_allocation(ctx, menu)
    ctx.info.update(allocation.counts())
    ctx.info["n_repair_downweighted"] = int(allocation.n_repair_downweighted)
    ctx.info["chosen_policy"] = f"fixed:{menu}@{ctx.cleaning_fraction}"
    return _triple(allocation.repaired, ctx.blob.label_column, allocation.sample_weight)


def variant_fixed_full(ctx):
    return _fixed_menu(ctx, "full")


def variant_fixed_delete_only(ctx):
    return _fixed_menu(ctx, "delete_only")


def variant_fixed_no_downweight(ctx):
    return _fixed_menu(ctx, "no_downweight")


def variant_fixed_no_repair(ctx):
    return _fixed_menu(ctx, "no_repair")


def _additivity(ctx: StrategyContext, use_delete: bool, use_repair: bool):
    """Apply the selected combination of deletion and repair sets with unit weights on retained rows."""
    from carveprep.config import Action
    allocation = _deployed_allocation(ctx)
    action = np.asarray(allocation.action)
    weight = np.ones(len(ctx.dirty))
    if use_delete:
        weight[action == int(Action.DELETE)] = 0.0
    table = ctx.dirty
    if use_repair:
        repaired = allocation.repaired.to_numpy(dtype=object).copy()
        keep_dirty = action != int(Action.REPAIR)
        repaired[keep_dirty] = ctx.dirty.to_numpy(dtype=object)[keep_dirty]
        table = pd.DataFrame(repaired, index=ctx.dirty.index, columns=ctx.dirty.columns)
    ctx.info.update(allocation.counts())
    ctx.info["chosen_policy"] = f"additivity:{'D' if use_delete else ''}{'R' if use_repair else ''}"
    return _triple(table, ctx.blob.label_column, weight)


def variant_add_none(ctx):
    return _additivity(ctx, False, False)


def variant_add_delete(ctx):
    return _additivity(ctx, True, False)


def variant_add_repair(ctx):
    return _additivity(ctx, False, True)


def variant_add_both(ctx):
    return _additivity(ctx, True, True)


def variant_certified(ctx: StrategyContext):
    """Use the betting e-process for adoption."""
    return _run_carveprep(ctx, ctx.cfg.with_updates(cleaning_fractions=(ctx.cleaning_fraction,),
                                               adoption_rule=AdoptionRule.CERTIFIED))


BUILDERS = {"four_actions": run_carveprep, "value_rule": variant_value_rule,
            "evidence_rule": variant_evidence_rule,
            "value_rule_influence_state": variant_value_rule_influence_state,
            "two_actions": variant_two_actions, "no_gate": variant_no_gate,
            "prior_only_signal": variant_prior_only_signal,
            "structural_only_signal": variant_structural_only_signal,
            "cell_level": run_repairall, "lora_mlp": run_carveprep, "certified_adoption": variant_certified,
            "proxy_probe": variant_proxy_probe, "one_stage": variant_one_stage,
            "label_after_repair": variant_label_after_repair,
            "repair_downweight": variant_repair_downweight,
            "order_only_adoption": variant_order_only_adoption,
            "repair_free_budget": variant_repair_free_budget,
            "label_after_repair_free": variant_label_after_repair_free,
            "add_none": variant_add_none, "add_delete": variant_add_delete,
            "add_repair": variant_add_repair, "add_both": variant_add_both,
            "fixed_full": variant_fixed_full, "fixed_delete_only": variant_fixed_delete_only,
            "fixed_no_downweight": variant_fixed_no_downweight, "fixed_no_repair": variant_fixed_no_repair}


def consumer_accuracy(consumer: str, prepared, split, blob, cfg, adapter, lora: bool,
                      train_seed: int | None = None, diagnostics: dict | None = None) -> float:
    """Score a prepared table on the clean held-out rows through the requested consumer end."""
    train_df, y, weight = prepared
    test = (split.test_X, split.test_y)
    if consumer == "support_set":
        return icl_accuracy(adapter, train_df, y, weight, test, diagnostics=diagnostics)
    reference = (split.reference_df[blob.feature_columns],
                 split.reference_df[blob.label_column].astype(str).to_numpy())
    return finetune_accuracy(train_df, y, weight, reference, test, cfg, lora, diagnostics=diagnostics,
                             train_seed=train_seed)


def build_parser() -> argparse.ArgumentParser:
    """The command line of the driver."""
    parser = argparse.ArgumentParser(description="F5 action ablation.")
    add_common_args(parser, "f5_action_ablation_raw.csv")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--train_seeds", nargs="*", type=int, default=None,
                        help="seeds of the final post-training run, one row each; the data seed when unset")
    parser.add_argument("--tag", default="")
    parser.add_argument("--extended_logging", action="store_true",
                        help="extra csv columns (balanced accuracy, macro F1, sizes, preparation and training "
                             "seconds, short post-training runs). With --artifacts_dir also each variant's prepared "
                             "table, per-record test predictions and the finalists' per-run reference accuracies")
    parser.set_defaults(rhos=[0.2], error_types=["mixture"], consumers=["train_set"])
    return parser


def main() -> int:
    """Sweep the F5 variant grid, appending one csv row per cell."""
    args = build_parser().parse_args()

    fields = FIELDS
    artifacts = None
    if args.extended_logging:
        from posttrain.tabpfn_lane.driver_io import ArtifactSink
        from posttrain.tabpfn_lane.f2_equal_budget_main import EXTENDED_FIELDS, adoption_record, macro_f1_of
        fields = FIELDS + EXTENDED_FIELDS
        artifacts = ArtifactSink(args.artifacts_dir) if args.artifacts_dir else None
    sink = RowSink(args.out, fields, KEYS,
                   report_fields=("dataset", "rho", "seed", "variant", "consumer", "test_acc",
                                  "mis_rewrite_rate", "wall_seconds", "status"))
    for dataset in args.datasets:
        for seed in args.seeds:
            cfg = build_config(args, seed)
            adapter = make_adapter(cfg)
            blob = load_blob(dataset, args, seed)
            split = build_split(blob, seed, args.reference_rows)
            for error_type in args.error_types:
                for rho in args.rhos:
                    dirty, truth = inject_training(split, error_spec(error_type, rho), seed,
                                                   blob.fds, blob.label_column)
                    train_seeds = args.train_seeds if args.train_seeds else [seed]
                    shared_scratch: dict = {}
                    for variant in args.variants:
                        base = {"dataset": dataset, "error_type": error_type, "rho": rho, "seed": seed,
                                "variant": variant, "status": "ok", "error": "", "tag": args.tag}
                        pending = [(c, ts) for c in args.consumers for ts in train_seeds
                                   if not sink.has(**base, consumer=c, train_seed=ts)]
                        if not pending:
                            continue
                        trace = {} if args.extended_logging else None
                        cell_cfg = (cfg if trace is None
                                    else cfg.with_updates(extra={**cfg.extra, "adoption_trace": trace}))
                        ctx = StrategyContext(blob, split, dirty, truth, cell_cfg, adapter,
                                              args.cleaning_fraction, scratch=shared_scratch)
                        started = time.perf_counter()
                        try:
                            prepared = BUILDERS[variant](ctx)
                        except Exception as exc:
                            for consumer, ts in pending:
                                sink.write(failed_row({**base, "consumer": consumer, "train_seed": ts}, exc))
                            continue
                        prepare_seconds = time.perf_counter() - started
                        quality = repair_quality(split.train_df, dirty, prepared[0])
                        counts = action_counts(dirty, prepared[0], prepared[2])
                        probe_runs, folder = 0, None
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
                        if artifacts is not None:
                            folder = artifacts.write_cell({**base, **counts, "method": variant,
                                                           "chosen_policy": ctx.info.get("chosen_policy", variant)},
                                                          prepared, ctx.info)
                        for consumer, ts in pending:
                            row = {**base, **counts, "consumer": consumer, "train_seed": ts,
                                   "mis_rewrite_rate": round(quality["mis_rewrite_rate"], 4),
                                   "chosen_policy": ctx.info.get("chosen_policy", variant),
                                   "n_repair_downweighted": ctx.info.get("n_repair_downweighted", 0)}
                            diagnostics: dict = {"_want_predictions": True} if args.extended_logging else {}
                            if args.extended_logging:
                                row.update({"n_test": int(len(split.test_y)),
                                            "n_ref_used": int(len(split.reference_df)),
                                            "probe_runs": probe_runs,
                                            "prep_seconds": round(prepare_seconds, 2)})
                            started = time.perf_counter()
                            try:
                                row["test_acc"] = round(consumer_accuracy(consumer, prepared, split, blob,
                                                                         cfg, adapter,
                                                                         variant == "lora_mlp", ts, diagnostics), 4)
                                row["ref_acc"] = round(diagnostics.get("ref_acc", float("nan")), 4)
                                row["best_epoch"] = diagnostics.get("best_epoch", "")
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
