"""Score the candidate preparations available under each action menu on the held-out split."""
from __future__ import annotations

import argparse
import time

import numpy as np

from carveprep.core.adoption.candidate_policies import build_candidates
from carveprep.core.ranking.lexicographic_rank import record_rank
from posttrain.tabpfn_lane.common import (DegenerateArm, StrategyContext, _carveprep_prefix, build_split,
                                          error_spec, finetune_accuracy, inject_training,
                                          majority_class_accuracy, reference_split, training_blob)
from posttrain.tabpfn_lane.driver_io import (RowSink, add_common_args, build_config, failed_row, load_blob,
                                             make_adapter)

FIELDS = ("dataset", "seed", "error_type", "rho", "candidate", "train_seed", "test_acc", "ref_acc",
          "best_epoch", "n_rows", "n_repaired", "n_deleted", "n_downweighted", "uses_repair",
          "uses_delete", "uses_downweight", "menus", "adopted", "wall_seconds", "status", "error", "tag")
KEYS = ("dataset", "seed", "error_type", "rho", "candidate", "train_seed", "tag")
MENUS = ("full", "delete_only", "no_downweight", "no_repair")


def composition(table, weights, dirty) -> dict[str, int]:
    """Count repaired, deleted and downweighted records in a candidate table."""
    w = np.ones(len(dirty)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    changed = table.astype(str).to_numpy() != dirty.astype(str).to_numpy()
    return {"n_rows": int(len(dirty)), "n_repaired": int(changed.any(axis=1).sum()),
            "n_deleted": int((w <= 0).sum()), "n_downweighted": int(((w > 0) & (w < 1)).sum())}


def menus_of(counts: dict[str, int]) -> tuple[str, ...]:
    """List the action menus that can represent the candidate."""
    repair, downweight = counts["n_repaired"] > 0, counts["n_downweighted"] > 0
    out = ["full"]
    if not repair and not downweight:
        out.append("delete_only")
    if not downweight:
        out.append("no_downweight")
    if not repair:
        out.append("no_repair")
    return tuple(out)


def main() -> int:
    """Score every candidate of the spectrum on the held-out split, one row per training seed."""
    parser = argparse.ArgumentParser(description="F7 reachable envelope over the candidate spectrum.")
    add_common_args(parser, "f7_envelope_raw.csv")
    parser.add_argument("--rho", type=float, default=0.4)
    parser.add_argument("--train_seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--tag", default="")
    parser.set_defaults(rhos=None, error_types=["mixture"], consumers=["train_set"])
    args = parser.parse_args()
    rhos = args.rhos if args.rhos else [args.rho]

    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("dataset", "error_type", "rho", "candidate", "train_seed", "ref_acc",
                                  "test_acc", "menus", "status"))
    for dataset in args.datasets:
        for seed in args.seeds:
            cfg = build_config(args, seed)
            if getattr(args, "spectrum_fractions", None):
                cfg = cfg.with_updates(extra={**cfg.extra, "spectrum_fractions": tuple(args.spectrum_fractions)})
            adapter = make_adapter(cfg)
            blob = load_blob(dataset, args, seed)
            split = build_split(blob, seed, args.reference_rows)
            development, _acceptance = reference_split(split.reference_df, cfg)
            reference = (development[blob.feature_columns],
                         development[blob.label_column].astype(str).to_numpy())
            test = (split.test_X, split.test_y)
            for error_type in args.error_types:
                for rho in rhos:
                    dirty, truth = inject_training(split, error_spec(error_type, rho), seed,
                                                   blob.fds, blob.label_column)
                    base = {"dataset": dataset, "seed": seed, "error_type": error_type, "rho": rho,
                            "status": "ok", "error": "", "tag": args.tag, "adopted": ""}
                    ctx = StrategyContext(blob, split, dirty, truth, cfg, adapter, args.cleaning_fraction)
                    grid = tuple(f for f in (cfg.extra.get("spectrum_fractions") or (args.cleaning_fraction,))
                                 if f <= args.cleaning_fraction) or (args.cleaning_fraction,)
                    spectrum_cfg = cfg.with_updates(cleaning_fractions=grid, action_menu="full")
                    try:
                        loop_blob = training_blob(ctx)
                        evidence, spectrum_cfg = _carveprep_prefix(ctx, spectrum_cfg, loop_blob)
                        score = record_rank(evidence, spectrum_cfg)
                        fds = evidence.dependencies if evidence.dependencies is not None else list(blob.fds)
                        candidates = build_candidates(dirty, fds, loop_blob, spectrum_cfg, development,
                                                      evidence, score)
                    except Exception as exc:                       # No available candidates.
                        sink.write(failed_row({**base, "candidate": "", "train_seed": ""}, exc))
                        continue
                    for name, (table, weights) in candidates.items():
                        counts = composition(table, weights, dirty)
                        menus = menus_of(counts)
                        shared = {**base, **counts, "candidate": name,
                                  "uses_repair": int(counts["n_repaired"] > 0),
                                  "uses_delete": int(counts["n_deleted"] > 0),
                                  "uses_downweight": int(counts["n_downweighted"] > 0),
                                  "menus": "|".join(menus)}
                        y = table[blob.label_column].astype(str).to_numpy()
                        weight = np.ones(len(table)) if weights is None else np.asarray(weights, dtype=float)
                        for train_seed in args.train_seeds:
                            probe = {k: shared.get(k, base.get(k)) for k in KEYS if k != "train_seed"}
                            if sink.has(**probe, train_seed=train_seed):
                                continue
                            row = {**shared, "train_seed": train_seed}
                            diagnostics: dict = {}
                            started = time.perf_counter()
                            try:
                                row["test_acc"] = round(finetune_accuracy(table, y, weight, reference, test,
                                                                         cfg, diagnostics=diagnostics,
                                                                         train_seed=train_seed), 4)
                            except DegenerateArm as exc:           # Insufficient training records.
                                row["test_acc"] = round(majority_class_accuracy(y[weight > 0], split.test_y), 4)
                                row["status"], row["error"] = "degenerate", str(exc)
                                row["wall_seconds"] = round(time.perf_counter() - started, 2)
                                sink.write(row)
                                continue
                            except Exception as exc:
                                sink.write(failed_row(row, exc))
                                continue
                            row["ref_acc"] = round(diagnostics.get("ref_acc", float("nan")), 4)
                            row["best_epoch"] = diagnostics.get("best_epoch", "")
                            row["wall_seconds"] = round(time.perf_counter() - started, 2)
                            sink.write(row)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
