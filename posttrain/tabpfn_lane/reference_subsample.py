"""Build nested reference subsets and separate training records from early-stopping records."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

ORDER_SALT = 7919          # Offset the data seed for the reference ordering.
STOP_EVERY = 5             # Within-class stride for early stopping records.


@dataclass(frozen=True)
class ReferenceSubsample:
    """Reference subset and its fitting and early-stopping partitions."""
    n: int                      # records in the subset
    n_full: int                 # records in the full reference frame
    frame: pd.DataFrame         # Subset in input order.
    ref_fit: pd.DataFrame       # appended to the training table
    ref_stop: pd.DataFrame      # early stopping of the appended arms and of ref_only
    missing: tuple              # classes of the full frame absent from ref_fit (empty when usable)


def interleaved_order(labels: np.ndarray, seed: int) -> np.ndarray:
    """Interleave the classes by normalized within-class rank using a seeded permutation."""
    rng = np.random.default_rng([int(seed), ORDER_SALT])
    labels = np.asarray(labels).astype(str)
    key = np.empty(len(labels), dtype=float)
    for value in np.unique(labels):
        positions = np.flatnonzero(labels == value)
        ranks = rng.permutation(len(positions))
        key[positions] = (ranks + rng.random(len(positions))) / len(positions)
    return np.argsort(key, kind="stable")


def subsample_reference(reference_df: pd.DataFrame, label_column: str, n: int, seed: int) -> ReferenceSubsample:
    """The first ``n`` records of the interleaved order (all of them when n <= 0 or n >= the frame)."""
    labels = reference_df[label_column].astype(str).to_numpy()
    order = interleaved_order(labels, seed)
    n_full = len(reference_df)
    n = n_full if (n <= 0 or n >= n_full) else int(n)
    chosen = order[:n]
    # Reserve every fifth record within each class for early stopping.
    class_rank = np.zeros(n_full, dtype=int)
    for value in np.unique(labels):
        members = order[labels[order] == value]
        class_rank[members] = np.arange(len(members))
    stop_mask = (class_rank[chosen] % STOP_EVERY) == STOP_EVERY - 1
    keep = np.sort(chosen)
    fit_idx, stop_idx = np.sort(chosen[~stop_mask]), np.sort(chosen[stop_mask])
    fit_labels = set(labels[fit_idx])
    missing = tuple(sorted(c for c in set(labels) if c not in fit_labels))
    return ReferenceSubsample(n=n, n_full=n_full,
                              frame=reference_df.iloc[keep].reset_index(drop=True),
                              ref_fit=reference_df.iloc[fit_idx].reset_index(drop=True),
                              ref_stop=reference_df.iloc[stop_idx].reset_index(drop=True),
                              missing=missing)


def with_reference(split, frame: pd.DataFrame):
    """Replace the reference frame while retaining the training and test partitions."""
    return replace(split, reference_df=frame)


def append_reference(prepared, ref_fit: pd.DataFrame, label_column: str):
    """The prepared table with ref_fit appended at weight one (deleted records keep weight zero)."""
    train_df, y, weight = prepared
    columns = list(train_df.columns)
    extra = ref_fit[columns] if all(c in ref_fit.columns for c in columns) else ref_fit
    table = pd.concat([train_df.reset_index(drop=True), extra.reset_index(drop=True)], ignore_index=True)
    labels = np.concatenate([np.asarray(y).astype(str), ref_fit[label_column].astype(str).to_numpy()])
    weights = np.concatenate([np.asarray(weight, dtype=float), np.ones(len(ref_fit))])
    return table, labels, weights


def ref_only_prepared(ref_fit: pd.DataFrame, label_column: str):
    """ref_only: the clean ref_fit records are the whole training table."""
    table = ref_fit.reset_index(drop=True)
    return table, table[label_column].astype(str).to_numpy(), np.ones(len(table))


APPENDED_STRATEGIES = {"ref_only": None, "nofix_plus_ref": "nofix", "clean_plus_ref": "clean"}


def plus_ref_name(method: str) -> str:
    """Row name of the appended variant of a method."""
    return f"{method}_plus_ref"
