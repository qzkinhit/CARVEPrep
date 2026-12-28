"""Compare preparation strategies on instruction records by held-out response loss."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from posttrain.tabpfn_lane.driver_io import RESULTS_DIR, RowSink, cfg_overrides, failed_row
from posttrain.llm_lane.common import (STRATEGIES, consumer_test_loss, build_context, text_action_counts,
                                       text_config)
from posttrain.llm_lane.text_data import (POOL_RECORDS, REFERENCE_RECORDS, TEST_RECORDS,
                                          TRAIN_RECORDS, build_text_split, load_pool)
from carveprep.models.qwen_text import DEFAULT_MODEL, MICRO_BATCH
from posttrain.tabpfn_lane.common import DegenerateArm

DATASET = "alpaca"
REGIME = "train_set"
DEFAULT_METHODS = ("nofix", "deleteall", "repairall", "downweightall", "random_delete",
                   "ref_loss_delete", "dedup_only", "carveprep")
FIELDS = ("dataset", "regime", "error_type", "rho", "seed", "method", "test_nll", "test_acc",
          "n_repaired", "n_deleted", "n_downweighted", "n_acted", "wall_seconds", "chosen_policy",
          "status", "error")
KEYS = ("dataset", "regime", "error_type", "rho", "seed", "method")
SMOKE = {"n_records": 300, "n_train": 210, "n_reference": 30, "n_test": 60, "seeds": [0],
         "finetune_steps": 20, "probe_steps": 20, "adoption_topk": 1, "batch_size": 4}


def parse_args() -> argparse.Namespace:
    """The command-line surface of the instruction lane."""
    parser = argparse.ArgumentParser(description="F8 equal-budget instruction-text comparison.")
    parser.add_argument("--corpus", choices=["alpaca", "generated"], default="alpaca")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="'tiny' builds the CPU test model")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--rhos", nargs="*", type=float, default=None)
    parser.add_argument("--rho", type=float, default=0.4)
    parser.add_argument("--error_types", nargs="*", default=["mixture"])
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    parser.add_argument("--cleaning_fraction", type=float, default=0.3)
    parser.add_argument("--n_records", type=int, default=POOL_RECORDS)
    parser.add_argument("--n_train", type=int, default=TRAIN_RECORDS)
    parser.add_argument("--n_reference", type=int, default=REFERENCE_RECORDS)
    parser.add_argument("--n_test", type=int, default=TEST_RECORDS)
    parser.add_argument("--batch_size", type=int, default=MICRO_BATCH)
    parser.add_argument("--finetune_steps", type=int, default=0,
                        help="optimizer steps of the consumer fine-tune; zero runs one full epoch")
    parser.add_argument("--probe_steps", type=int, default=200,
                        help="optimizer steps of the adoption probe on each shortlisted candidate")
    parser.add_argument("--adoption_topk", type=int, default=3)
    parser.add_argument("--smoke", action="store_true", help="300 records, one seed, 20 steps")
    parser.add_argument("--cfg", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override any CARVEPrepConfig field from the command line")
    parser.add_argument("--out", default=str(RESULTS_DIR / "f8_text_equal_budget_raw.csv"))
    # Configure the instruction action-value estimator.
    parser.add_argument("--value_scorer", choices=["icl", "lora"], default="icl",
                        help="probe of the text perturbation trials: in-context loss or a short LoRA run")
    parser.add_argument("--value_score_records", type=int, default=128)
    parser.add_argument("--value_demos", type=int, default=3)
    parser.add_argument("--value_demo_tokens", type=int, default=256)
    parser.add_argument("--value_icl_batch", type=int, default=4)
    parser.add_argument("--value_lora_steps", type=int, default=30)
    parser.add_argument("--value_score_filter", choices=["none", "clean_evidence"], default="none",
                        help="scoring records of the trial: all held-aside records, or those without text evidence")
    parser.add_argument("--artifacts_dir", default=None,
                        help="write per-cell info.json, records.csv and per-test-record losses here")
    # Read the parent allocation for the deletion-only comparisons.
    parser.add_argument("--delonly_plan_dir", default=None,
                        help="artifacts dir holding the parent arms' records.csv for the deletion-only arms")
    args = parser.parse_args()
    if args.smoke:
        for key, value in SMOKE.items():
            setattr(args, key, value)
    return args


def _cell_dir(args, error_type: str, rho: float, seed: int, method: str) -> str:
    """Artifact directory of one (error type, rho, seed, method) cell."""
    path = os.path.join(args.artifacts_dir, f"{error_type}_rho{rho}", f"seed{seed}", method)
    os.makedirs(path, exist_ok=True)
    return path


def _test_loss_with_artifacts(ctx, prepared, args, error_type, rho, seed, method) -> float:
    """The consumer of ``consumer_test_loss``, also saving each held-out record's loss for paired tests."""
    from carveprep.models.qwen_text import release_model
    from posttrain.llm_lane.common import MIN_CONSUMER_RECORDS
    records, weight = prepared
    keep = np.flatnonzero(np.asarray(weight, dtype=float) > 0.0)
    if keep.size < MIN_CONSUMER_RECORDS:
        raise DegenerateArm(f"{keep.size} records left for the training-set consumer")
    model = ctx.adapter.finetune(records, weight, args.finetune_steps, args.batch_size)
    losses = ctx.adapter.model_nll(model, ctx.split.test_df, args.batch_size)
    release_model(model)
    np.savez(os.path.join(_cell_dir(args, error_type, rho, seed, method), "test_losses.npz"),
             loss=losses.astype(np.float32))
    return float(losses.mean())


def _write_cell_info(ctx, row, args, error_type, rho, seed, method) -> None:
    """Write info.json (the row, the value-path report, the adopted candidate's scores) and records.csv."""
    path = _cell_dir(args, error_type, rho, seed, method)
    records = ctx.info.get("_records")
    if records is not None:
        records.to_csv(os.path.join(path, "records.csv"), index=False)
    info = {k: v for k, v in ctx.info.items() if k != "_records"}
    with open(os.path.join(path, "info.json"), "w") as handle:
        json.dump({"row": row, "info": info}, handle, indent=1, default=str)


def main() -> int:
    """Sweep the F8 grid, appending one csv row per cell and resuming from what is on disk."""
    args = parse_args()
    from carveprep.models.qwen_text import QwenTextAdapter
    rhos = args.rhos if args.rhos else [args.rho]
    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("rho", "seed", "method", "test_nll", "n_acted", "wall_seconds",
                                  "chosen_policy", "status"))
    adapter = QwenTextAdapter(args.model, device=args.device, seed=args.seeds[0])
    pool = load_pool(args.corpus, args.n_records, seed=0)
    for seed in args.seeds:
        adapter.seed = int(seed)
        split = build_text_split(pool, seed, args.n_train, args.n_reference, args.n_test)
        cfg = text_config(seed, args.device, args.cleaning_fraction, args.probe_steps,
                          args.adoption_topk)
        overrides = cfg_overrides(args)
        cfg = cfg.with_updates(**overrides) if overrides else cfg
        base_test_loss = float(adapter.nll(split.test_df, args.batch_size).mean())
        for error_type in args.error_types:
            for rho in rhos:
                base = {"dataset": DATASET, "regime": REGIME, "error_type": error_type, "rho": rho,
                        "seed": seed, "status": "ok", "error": "", "test_acc": ""}
                pending = [m for m in args.methods if not sink.has(**base, method=m)]
                if not pending:
                    continue
                ctx = build_context(split, rho, seed, adapter, cfg, args.cleaning_fraction,
                                    error_type, args.batch_size)
                ctx.value_options = {"scorer": args.value_scorer, "score_records": args.value_score_records,
                                     "demos": args.value_demos, "demo_tokens": args.value_demo_tokens,
                                     "icl_batch": args.value_icl_batch, "lora_steps": args.value_lora_steps,
                                     "batch_size": args.batch_size, "score_filter": args.value_score_filter}
                if args.delonly_plan_dir:
                    ctx.plan_files = {parent: os.path.join(args.delonly_plan_dir, f"{error_type}_rho{rho}",
                                                           f"seed{seed}", parent, "records.csv")
                                      for parent in ("carveprep", "carveprep_value")}
                for method in pending:
                    row = {**base, "method": method}
                    started = time.perf_counter()
                    try:
                        prepared = STRATEGIES[method](ctx)
                    except Exception as exc:
                        sink.write(failed_row(row, exc))
                        continue
                    row.update(text_action_counts(ctx, prepared))
                    row["chosen_policy"] = ctx.info.get("chosen_policy", "")
                    try:
                        if args.artifacts_dir:
                            row["test_nll"] = round(_test_loss_with_artifacts(
                                ctx, prepared, args, error_type, rho, seed, method), 4)
                        else:
                            row["test_nll"] = round(consumer_test_loss(ctx, prepared, args.finetune_steps,
                                                                       args.batch_size), 4)
                    except DegenerateArm as exc:          # Insufficient training records.
                        row.update({"test_nll": round(base_test_loss, 4), "status": "degenerate",
                                    "error": str(exc)})
                    except Exception as exc:
                        sink.write(failed_row(row, exc))
                        continue
                    row["wall_seconds"] = round(time.perf_counter() - started, 2)
                    sink.write(row)
                    if args.artifacts_dir:
                        _write_cell_info(ctx, row, args, error_type, rho, seed, method)
                    ctx.info.pop("chosen_policy", None)
                    ctx.info.pop("value", None)
                    ctx.info.pop("_records", None)
                    ctx.info.pop("deletion_only", None)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
