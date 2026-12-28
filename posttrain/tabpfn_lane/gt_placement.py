#!/usr/bin/env python
"""Compare fixed policies across placements of known errors on a stored split."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np
import pandas as pd

FIXED = {"nofix": 0, "repairall": 1, "deleteall": 2, "downweightall": 3, "mixed_91": 91, "mixed_8449": 8449}
PLACEMENTS = {"p8449": ("gt_placement_8449", 359, "matched8449_359_masks.npz", "matched8449_359_subset_{:02d}_model_0"),
              "p91": ("gt_placement_91", 217, "counterexample_sweep_masks.npz", "counterexample_subset_{:02d}_model_0")}
N_PLACEMENTS = 32
FIELDS = ("run_id", "dataset", "seed", "train_seed", "method", "tag", "encoder", "error_type", "rho", "placement",
          "m_cells", "n_kept", "kappa", "eta", "test_acc", "test_correct", "test_rows", "balanced_acc", "ref_acc",
          "best_epoch", "n_oov_cells", "oracle_record_writes", "oracle_label_writes", "wall_seconds",
          "status", "error")


def restore_frame(record: dict) -> pd.DataFrame:
    """A frame stored as its column list and its rows of strings."""
    return pd.DataFrame(record["data"], columns=record["columns"])


def repair_table(dirty: pd.DataFrame, candidates: list, gate: np.ndarray, repair: np.ndarray) -> pd.DataFrame:
    """The dirty table with the gated candidate values written on the records ``repair`` marks."""
    values = dirty.astype(str).to_numpy(copy=True).astype(object)
    mask = np.asarray(gate, bool) & np.asarray(repair, bool)[:, None]
    values[mask] = np.asarray(candidates, object)[mask]
    return pd.DataFrame(values, columns=dirty.columns)


def transform(frame: pd.DataFrame, encoder: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Transform features and labels with the stored encoder."""
    from carveprep.utils.encoding import _numeric_view
    matrix = {}
    for column in encoder["features"]:
        spec = encoder["columns"][column]
        if spec["kind"] == "numeric":
            matrix[column] = _numeric_view(frame[column]).fillna(spec["fill"]).to_numpy(float)
        else:
            vocabulary = {value: code for code, value in enumerate(spec["vocabulary"])}
            matrix[column] = frame[column].astype(str).map(vocabulary).fillna(spec["unknown"]).to_numpy(float)
    labels = {value: code for code, value in enumerate(encoder["labels"])}
    target = frame[encoder["label"]].astype(str).map(labels)
    assert target.notna().all(), "the query frames hold a class the stored encoder does not"
    return pd.DataFrame(matrix), target.to_numpy(np.int64)


def read_plan(plan_dir: Path, query_dir: Path) -> tuple[dict, object]:
    """The query payload and the plan arrays."""
    payload = json.loads((query_dir / "ideal_payload.json").read_text())
    assert len(payload["checkpoint"]["data"]) == 168 and len(payload["selection"]["data"]) == 180
    assert payload["encoder"] == json.loads((plan_dir / "payload.json").read_text())["encoder"]
    plan = np.load(plan_dir / "plans.npz", allow_pickle=False)
    assert plan["weights"].dtype == np.float64
    return payload, plan


def placement_masks(errors: np.ndarray, m: int, count: int = N_PLACEMENTS) -> list[np.ndarray]:
    """Generate a mask of ``m`` erroneous cells for each placement seed."""
    flat = np.flatnonzero(errors.ravel(order="C"))
    masks = []
    for seed in range(count):
        chosen = np.random.default_rng(seed).choice(flat, m, replace=False)
        mask = np.zeros(errors.size, bool)
        mask[chosen] = True
        masks.append(mask.reshape(errors.shape))
    return masks


def build_parser() -> argparse.ArgumentParser:
    """The command line of the driver."""
    parser = argparse.ArgumentParser(description="Ground-truth placements against fixed policies.")
    parser.add_argument("--plan_dir", type=Path, required=True, help="folder of payload.json, plans.npz")
    parser.add_argument("--query_dir", type=Path, required=True, help="folder of ideal_payload.json")
    parser.add_argument("--truth_dir", type=Path, required=True,
                        help="folder of gt_training_frame.json and the recorded placement masks")
    parser.add_argument("--group", required=True, choices=("fixed", "p8449", "p91"))
    parser.add_argument("--model_seed", type=int, required=True)
    parser.add_argument("--encoder", required=True, choices=("c6", "ordinal"))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True, help="csv file, rows already present are skipped on resume")
    parser.add_argument("--artifacts_dir", required=True, help="folder of the per-record test correctness files")
    parser.add_argument("--limit", type=int, default=None, help="first K runs only")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    return parser


def main() -> int:
    args = build_parser().parse_args()

    import torch
    from carveprep.config import CARVEPrepConfig, PriorBackend
    from carveprep.training.finetune_loop import finetune_tabpfn, icl_rowscores
    from carveprep.utils.contracts import TrainingSet
    from posttrain.tabpfn_lane.common import consumer_frames

    payload, plan = read_plan(args.plan_dir, args.query_dir)
    truth = restore_frame(json.loads((args.truth_dir / "gt_training_frame.json").read_text())).astype(str)
    dirty = restore_frame(payload["dirty"]).astype(str)
    errors = dirty.values != truth.values
    assert errors.shape == (252, 7) and int(errors.sum()) == 955, (errors.shape, int(errors.sum()))
    label = payload["label"]
    label_col = list(dirty.columns).index(label)
    features = list(payload["features"])
    reference = restore_frame(payload["checkpoint"])
    test = restore_frame(payload["selection"])
    assert len(reference) == 168 and len(test) == 180
    encoder = payload["encoder"]
    vocab_oov = np.zeros(errors.shape, bool)
    for name, spec in encoder["columns"].items():
        if spec["kind"] == "categorical":
            vocab_oov[:, list(dirty.columns).index(name)] = ~truth[name].isin(spec["vocabulary"]).to_numpy()
    print(json.dumps({"encoder": args.encoder, "group": args.group,
                      "model_seed": args.model_seed, "training_config": payload["training_config"],
                      "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}), flush=True)

    runs = []
    if args.group == "fixed":
        for method, cid in FIXED.items():
            runs.append({"method": method, "cid": cid, "placement": "", "m": 0})
    else:
        method, m, npz, key = PLACEMENTS[args.group]
        recorded = np.load(args.truth_dir / npz)
        for placement, mask in enumerate(placement_masks(errors, m)):
            assert np.array_equal(mask, recorded[key.format(placement)]), f"mask {placement} differs from the recorded one"
            runs.append({"method": method, "cid": None, "placement": placement, "m": m, "mask": mask})
    if args.limit:
        runs = runs[:args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    artifacts = Path(args.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    done = set()
    new = not out.exists() or out.stat().st_size == 0
    if not new:
        with out.open(newline="") as handle:
            done = {row["run_id"] for row in csv.DictReader(handle)}
    handle = out.open("a", newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        writer.writeheader()
        handle.flush()

    seed = args.model_seed
    base_cfg = CARVEPrepConfig(device=args.device, prior_backend=PriorBackend.LIGHTGBM, finetune_epochs=3, seed=0)
    for run in runs:
        place = run["placement"]
        run_id = f"{args.tag}_{run['method']}" + (f"_p{place:02d}" if place != "" else "") + f"_m{seed}"
        if run_id in done:
            continue
        row = {"run_id": run_id, "dataset": "flights", "seed": 0, "train_seed": seed, "method": run["method"],
               "tag": args.tag, "encoder": args.encoder, "error_type": "mixture", "rho": 0.4, "placement": place,
               "m_cells": run["m"], "status": "ok", "error": ""}
        started = time.perf_counter()
        outcome = None
        try:
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            if run["cid"] is None:
                values = dirty.values.copy()
                values[run["mask"]] = truth.values[run["mask"]]
                frame = dirty.copy()
                frame.iloc[:, :] = values
                weights = np.ones(252)
                assert int((frame.values != truth.values).sum()) == 955 - run["m"]
                row.update({"n_oov_cells": int((run["mask"] & vocab_oov).sum()),
                            "oracle_record_writes": int(run["mask"].any(axis=1).sum()),
                            "oracle_label_writes": int(run["mask"][:, label_col].sum())})
            else:
                frame = repair_table(dirty, payload["candidates"], plan["gate"], plan["repair"][run["cid"]])
                weights = plan["weights"][run["cid"]]
            raw_errors = (frame.astype(str).values != truth.values).sum(axis=1)
            row["kappa"] = float(weights @ raw_errors / errors.size)
            row["eta"] = float(weights.sum() ** 2 / (weights @ weights) / len(weights))
            keep = np.flatnonzero(weights > 0)
            row["n_kept"] = int(keep.size)
            if args.encoder == "c6":
                x, y = transform(frame, encoder)
                support_x, support_y = x.iloc[keep].reset_index(drop=True), y[keep]
                ref_pair = transform(reference, encoder)
                test_x, test_y = transform(test, encoder)
            else:
                frames = consumer_frames(frame, frame[label].astype(str).to_numpy(), weights,
                                         (reference[features], reference[label].astype(str).to_numpy()),
                                         (test[features], test[label].astype(str).to_numpy()))
                assert np.array_equal(frames.keep, keep)
                support_x, support_y = frames.support_X, frames.support_y
                ref_pair = (frames.reference_X, frames.reference_y)
                test_x, test_y = frames.test_X, frames.test_y
            training = TrainingSet(X=support_x, y=support_y, sample_weight=np.asarray(weights)[keep], kept_index=keep)
            cfg = base_cfg.with_updates(**{**payload["training_config"], "seed": seed})
            outcome = finetune_tabpfn(training, cfg, ref_pair, seed=seed)
            correct = icl_rowscores(outcome, support_x, support_y, test_x, test_y)
            assert len(correct) == 180 and np.isfinite(correct).all()
            np.save(artifacts / f"{run_id}_test_correctness.npy", correct)
            per_class = [float(correct[np.asarray(test_y) == c].mean()) for c in np.unique(test_y)]
            row.update({"test_acc": float(correct.mean()), "test_correct": int(correct.sum()), "test_rows": 180,
                        "balanced_acc": float(np.mean(per_class)), "ref_acc": float(max(outcome.ref_acc_curve)),
                        "best_epoch": int(outcome.best_epoch)})
        except Exception as exc:
            traceback.print_exc()
            row.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        row["wall_seconds"] = round(time.perf_counter() - started, 2)
        writer.writerow(row)
        handle.flush()
        print(json.dumps({k: row.get(k) for k in ("run_id", "kappa", "eta", "n_kept", "m_cells", "n_oov_cells", "test_acc",
                                                  "test_correct", "ref_acc", "best_epoch", "wall_seconds", "status",
                                                  "error")}), flush=True)
        del outcome
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    handle.close()
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
