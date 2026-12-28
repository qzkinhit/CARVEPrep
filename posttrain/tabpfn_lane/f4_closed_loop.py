"""Compare fixed and scheduled preparation and post-training rounds."""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict

import numpy as np

from carveprep.config import AdoptionRule
from carveprep.training.closed_loop import run_closed_loop
from posttrain.tabpfn_lane.common import (build_split, error_spec, finetune_accuracy, inject_training,
                                          posttrained_accuracy, training_blob)
from posttrain.tabpfn_lane.common import StrategyContext
from posttrain.tabpfn_lane.driver_io import (RowSink, add_common_args, build_config, failed_row,
                                             load_blob, make_adapter)

COUNT_FIELDS = ("n_repair", "n_delete", "n_downweight", "n_retain")
FIELDS = ("dataset", "seed", "error_type", "rho", "adoption_rule", "round", "chosen_policy", "adopted",
          "ref_acc", "test_acc", "slice_loss", *COUNT_FIELDS, "wall_seconds", "status", "error",
          "final_test_acc", "arm", "reward", "kept", "retained_ref_acc",
          "mode", "auc_prior_used", "n_short_runs", "tag", "feedback_mode", "winner_score", "incumbent_score",
          "nofix_score")
KEYS = ("dataset", "seed", "error_type", "rho", "adoption_rule", "round", "mode", "tag")
# Record the reference and test accuracy of the final table for each training seed.
FINAL_FIELDS = ("dataset", "seed", "error_type", "rho", "adoption_rule", "mode", "tag", "train_seed",
                "chosen_policy", "n_rounds", "rounds_adopted", "n_short_runs", "ref_acc", "best_epoch",
                "test_acc", "wall_seconds", "status", "error")
FINAL_KEYS = ("dataset", "seed", "error_type", "rho", "adoption_rule", "mode", "tag", "train_seed")


def round_row(record, base: dict, final_test_acc: float | str = "") -> dict:
    """Format a round's action counts, accuracy and adoption decision for CSV output."""
    payload = record if isinstance(record, dict) else asdict(record)
    counts = payload.get("counts") or {}
    adopted = payload["adopted"] if "adopted" in payload else payload.get("chosen_policy", "nofix") != "nofix"
    row = {**base, "round": payload.get("round", ""), "chosen_policy": payload.get("chosen_policy", ""),
           "adopted": int(bool(adopted)),
           "ref_acc": payload.get("ref_acc", ""), "test_acc": payload.get("test_acc", ""),
           "slice_loss": payload.get("slice_loss", payload.get("slice_loss_mean", "")),
           "wall_seconds": payload.get("wall_seconds", ""), "final_test_acc": final_test_acc,
           "arm": payload.get("arm", ""), "reward": payload.get("reward", ""),
           "kept": payload.get("kept", ""), "retained_ref_acc": payload.get("retained_ref_acc", "")}
    row.update({field: counts.get(field, "") for field in COUNT_FIELDS})
    row["n_short_runs"] = payload.get("n_short_runs", "")
    scores = payload.get("candidate_scores") or {}
    chosen = payload.get("chosen_policy", "")
    row["winner_score"] = scores.get(f"{chosen}|finetune", scores.get(chosen, ""))
    row["incumbent_score"] = scores.get("incumbent|finetune", scores.get("incumbent", ""))
    row["nofix_score"] = scores.get("nofix|finetune", scores.get("nofix", ""))
    row.setdefault("mode", "")
    row.setdefault("tag", "")
    row.setdefault("feedback_mode", "")
    row.setdefault("auc_prior_used", "")
    return row


def prior_auc(record, label_truth) -> float | str:
    """AUC of the prior a round allocated with against the injected label-noise mask, blank when undefined."""
    prior = getattr(record, "prior_used", None) if not isinstance(record, dict) else record.get("prior_used")
    if prior is None or label_truth is None:
        return ""
    truth = np.asarray(label_truth, dtype=bool).reshape(-1)
    values = np.asarray(prior, dtype=float).reshape(-1)
    if truth.size != values.size or truth.all() or not truth.any():
        return ""
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(truth, values)), 4)


def write_cell(sink, records: list, base: dict, final_test_acc: float | str, elapsed: float,
               label_truth=None) -> None:
    """Write one row per round and place the final score in the last test accuracy field."""
    for position, record in enumerate(records):
        row = round_row(record, base, final_test_acc)
        row["wall_seconds"] = row["wall_seconds"] or elapsed
        row["auc_prior_used"] = prior_auc(record, label_truth)
        if position == len(records) - 1:
            row["test_acc"] = final_test_acc
        sink.write(row)


def final_test_accuracy(table, weight, outcome, split, blob, cfg, train_seed: int | None = None,
                        diagnostics: dict | None = None) -> float:
    """Score the retained table and model on the test split."""
    y = table[blob.label_column].astype(str).to_numpy()
    reference = (split.reference_df[blob.feature_columns],
                 split.reference_df[blob.label_column].astype(str).to_numpy())
    test = (split.test_X, split.test_y)
    if outcome is None:
        return round(finetune_accuracy(table, y, weight, reference, test, cfg, diagnostics=diagnostics,
                                       train_seed=train_seed), 4)
    return round(posttrained_accuracy(outcome, table, y, weight, reference, test), 4)


def retained_round(records: list):
    """Return the last adopted round of a fixed schedule."""
    adopted = [record for record in records if record.adopted]
    assert adopted, "the first round is adopted unconditionally, so a loop always has an incumbent"
    return adopted[-1]


def _slice_as_round(entry) -> dict:
    """Convert a scheduled slice to a round record."""
    return {"round": entry.index, "chosen_policy": f"{entry.arm}:{entry.chosen_policy or 'none'}",
            "ref_acc": entry.reference_accuracy, "test_acc": entry.test_accuracy,
            "wall_seconds": entry.cost_seconds,
            "counts": entry.counts, "arm": entry.arm, "reward": entry.reward, "kept": int(entry.kept),
            "retained_ref_acc": entry.retained_accuracy}


def main() -> int:
    """Run the closed loop for every (dataset, seed, adoption rule) cell and write one row per round."""
    parser = argparse.ArgumentParser(description="F4 closed-loop rounds.")
    add_common_args(parser, "f4_closed_loop_raw.csv")
    parser.add_argument("--rounds", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scheduled", action="store_true",
                      help="spend each slice on the arm with the higher measured return per unit cost, "
                           "instead of alternating allocate and post-train at a fixed ratio")
    mode.add_argument("--prepare_once", action="store_true",
                      help="allocate once, then spend the remaining slices on post-training")
    mode.add_argument("--train_only", action="store_true",
                      help="spend every slice of the same budget on the post-train arm over the "
                           "untouched table, with no allocation at all")
    mode.add_argument("--union", action="store_true",
                      help="compare the incumbent and new candidates against NoFix and keep the winner; "
                           "use a convex prior update and include feedback flags in the label mask")
    parser.add_argument("--train_seeds", nargs="*", type=int, default=None,
                        help="seeds of the final post-training run of the retained table, one final.csv row "
                             "each; the data seed when unset")
    parser.add_argument("--tag", default="")
    parser.add_argument("--adoption_rules", nargs="*", default=[AdoptionRule.BOOTSTRAP.value],
                        choices=[rule.value for rule in AdoptionRule])
    parser.set_defaults(rhos=[0.2], error_types=["mixture"], consumers=["train_set"])
    args = parser.parse_args()

    mode_name = ("scheduled" if args.scheduled else "prepare_once" if args.prepare_once
                 else "train_only" if args.train_only else "union" if args.union else "alternating")
    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("dataset", "seed", "adoption_rule", "round", "chosen_policy",
                                  "ref_acc", "test_acc", "final_test_acc", "wall_seconds", "status"))
    final_sink = RowSink(str(args.out).replace("raw.csv", "final.csv"), FINAL_FIELDS, FINAL_KEYS,
                         report_fields=("dataset", "seed", "mode", "train_seed", "chosen_policy", "ref_acc",
                                        "test_acc", "status"))
    for dataset in args.datasets:
        for seed in args.seeds:
            blob = load_blob(dataset, args, seed)
            split = build_split(blob, seed, args.reference_rows)
            train_seeds = args.train_seeds if args.train_seeds else [seed]
            for error_type in args.error_types:
                for rho in args.rhos:
                    dirty, truth = inject_training(split, error_spec(error_type, rho), seed,
                                                   blob.fds, blob.label_column)
                    columns = list(dirty.columns)
                    label_truth = (truth[:, columns.index(blob.label_column)]
                                   if blob.label_column in columns else None)
                    for rule in args.adoption_rules:
                        base = {"dataset": dataset, "seed": seed, "error_type": error_type, "rho": rho,
                                "adoption_rule": rule, "status": "ok", "error": "", "mode": mode_name,
                                "tag": args.tag, "feedback_mode": ""}
                        if all(sink.has(**base, round=r) for r in range(args.rounds)) and \
                                all(final_sink.has(**base, train_seed=ts) for ts in train_seeds):
                            continue
                        overrides = dict(adoption_rule=AdoptionRule(rule), closed_loop_rounds=args.rounds)
                        if args.union:
                            overrides.update(feedback_union=True, feedback_eligibility=True,
                                             feedback_merge="convex")
                        cfg = build_config(args, seed, **overrides)
                        if getattr(args, "spectrum_fractions", None):
                            # Limit the fraction grid to the configured budget.
                            grid = tuple(f for f in args.spectrum_fractions if f <= args.cleaning_fraction)
                            cfg = cfg.with_updates(cleaning_fractions=grid or (args.cleaning_fraction,))
                        base["feedback_mode"] = cfg.feedback_mode
                        adapter = make_adapter(cfg)
                        loop_blob = training_blob(StrategyContext(blob, split, dirty, truth, cfg, adapter,
                                                                  args.cleaning_fraction))
                        started = time.perf_counter()
                        try:
                            if args.scheduled or args.train_only or args.prepare_once:
                                from carveprep.training.scheduler import ARMS, run_schedule
                                slices = 2 * args.rounds
                                forced = (("allocate",) + ("posttrain",) * (slices - 1)
                                          if args.prepare_once else None)
                                history, table, weight, model = run_schedule(
                                    loop_blob, cfg, split.reference_df, adapter, slices=slices,
                                    seed=seed, arms=("posttrain",) if args.train_only else ARMS,
                                    forced_arms=forced,
                                    on_slice=lambda t, w, m: final_test_accuracy(t, w, m, split, blob, cfg))
                                records = [_slice_as_round(entry) for entry in history]
                            else:
                                records = run_closed_loop(loop_blob, cfg, split.reference_df, adapter,
                                                          args.rounds)
                                incumbent = retained_round(records)
                                table, weight, model = incumbent.table, incumbent.sample_weight, None
                            finals = []
                            for ts in train_seeds:
                                diagnostics: dict = {}
                                final_started = time.perf_counter()
                                acc = final_test_accuracy(table, weight, model, split, blob, cfg, ts, diagnostics)
                                finals.append({**base, "train_seed": ts, "test_acc": acc,
                                               "ref_acc": round(diagnostics.get("ref_acc", float("nan")), 4),
                                               "best_epoch": diagnostics.get("best_epoch", ""),
                                               "wall_seconds": round(time.perf_counter() - final_started, 2)})
                                if model is not None:
                                    break          # Evaluate the retained model once.
                            final_acc = finals[0]["test_acc"]
                        except Exception as exc:
                            sink.write(failed_row({**base, "round": ""}, exc))
                            continue
                        write_cell(sink, records, base, final_acc,
                                   round(time.perf_counter() - started, 2), label_truth)
                        chosen = getattr(records[-1], "chosen_policy", None) if records else ""
                        retained = None
                        for record in records:
                            if getattr(record, "adopted", False) if not isinstance(record, dict) else record.get("adopted"):
                                retained = record
                        chosen = (getattr(retained, "chosen_policy", chosen) if retained is not None else chosen)
                        adopted_rounds = sum(1 for record in records
                                             if (getattr(record, "adopted", False) if not isinstance(record, dict)
                                                 else bool(record.get("adopted"))))
                        short_runs = sum(int(getattr(record, "n_short_runs", 0) or 0) for record in records
                                         if not isinstance(record, dict))
                        for entry in finals:
                            final_sink.write({**entry, "chosen_policy": chosen, "n_rounds": len(records),
                                              "rounds_adopted": adopted_rounds, "n_short_runs": short_runs})
    final_sink.close()
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
