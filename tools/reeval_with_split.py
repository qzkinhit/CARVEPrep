"""Re-evaluate prepared tables under a 60/20/20 training, reference and test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from carveprep.utils.contracts import DatasetBlob
from carveprep.utils.metrics import detection_metrics, paired_rowscores, redr_metric, repair_quality
from tools.dataset_io import error_mask, load_dataset

TRAIN_FRACTION, VAL_FRACTION = 0.6, 0.2
SPLIT_SEED = 42


def unified_split(n: int, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """60/20/20 record split (train pool, reference frame, held-out test), sorted index arrays."""
    assert n >= 5, f"cannot split {n} records into 60/20/20"
    order = np.random.default_rng(seed).permutation(n)
    n_train = int(round(TRAIN_FRACTION * n))
    n_val = int(round(VAL_FRACTION * n))
    return (np.sort(order[:n_train]), np.sort(order[n_train:n_train + n_val]),
            np.sort(order[n_train + n_val:]))


def reference_frame(blob: DatasetBlob, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Return the validation rows from the clean table when available or from the dirty table otherwise."""
    _, val_idx, _ = unified_split(len(blob.dirty), seed)
    source = blob.dirty if blob.clean is None else blob.clean
    return source.iloc[val_idx].reset_index(drop=True)


def test_frame(blob: DatasetBlob, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """The held-out test rows, clean whenever a clean counterpart exists."""
    _, _, test_idx = unified_split(len(blob.dirty), seed)
    source = blob.dirty if blob.clean is None else blob.clean
    return source.iloc[test_idx].reset_index(drop=True)


def reeval_prepared(blob: DatasetBlob, repaired: pd.DataFrame,
                    sample_weight: np.ndarray | None = None,
                    seed: int = SPLIT_SEED) -> dict:
    """Compute preparation metrics on the training pool and a probe score on held-out records."""
    assert len(repaired) == len(blob.dirty), f"repaired has {len(repaired)} rows, blob has {len(blob.dirty)}"
    train_idx, _, test_idx = unified_split(len(blob.dirty), seed)
    weight = None if sample_weight is None else np.asarray(sample_weight, dtype=float).reshape(-1)
    out: dict = {"dataset": blob.name, "n_records": int(len(blob.dirty)),
                 "n_train": int(train_idx.size), "n_test": int(test_idx.size), "split_seed": seed}

    if blob.clean is not None:
        clean_tr = blob.clean.iloc[train_idx].reset_index(drop=True)
        dirty_tr = blob.dirty.iloc[train_idx].reset_index(drop=True)
        repaired_tr = repaired.iloc[train_idx].reset_index(drop=True)
        true_mask = error_mask(blob)[train_idx]
        flagged = repaired_tr.astype(str).to_numpy() != dirty_tr.astype(str).to_numpy()
        out.update({f"detection_{k}": v for k, v in detection_metrics(true_mask, flagged).items()})
        out.update(repair_quality(clean_tr, dirty_tr, repaired_tr))
        out.update(redr_metric(clean_tr, dirty_tr, repaired_tr,
                               None if weight is None else weight[train_idx]))

    prepared_train = repaired.iloc[train_idx].reset_index(drop=True)
    held_out = (blob.dirty if blob.clean is None else blob.clean).iloc[test_idx].reset_index(drop=True)
    rowscores = paired_rowscores(prepared_train, None if weight is None else weight[train_idx],
                                 held_out, blob.label_column, blob.task_type, blob.feature_columns)
    out["downstream"] = None if rowscores is None else float(np.mean(rowscores))
    out["metric"] = "acc" if blob.task_type == "classification" else "neg_sq_error"
    return out


def main() -> None:
    """CLI: re-evaluate a prepared csv against its dataset under the unified split."""
    parser = argparse.ArgumentParser(description="Re-evaluate a prepared table under the unified 60/20/20 split.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repaired", required=True, help="csv with the prepared table, same row order")
    parser.add_argument("--sample_weight", default=None, help="optional .npy of per-record weights")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--out", default=None, help="write the metric dict as json here")
    args = parser.parse_args()

    blob = load_dataset(args.dataset, max_rows=args.max_rows, data_root=args.data_root)
    repaired = pd.read_csv(args.repaired, low_memory=False)
    weight = None if args.sample_weight is None else np.load(args.sample_weight)
    result = reeval_prepared(blob, repaired, weight, seed=args.seed)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
