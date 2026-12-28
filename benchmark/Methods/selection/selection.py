"""Encode the pool and reference data, compute selection scores and assign binary weights."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from benchmark.Methods.selection.scorers import NEEDS_LABELS, NEEDS_PROBE, Pool, Reference, SCORERS
from carveprep.utils.encoding import ordinal_encode

KEEP_FRACTION = 0.7      # records kept by every selection baseline unless overridden
PROBE_FOLDS = 3


def _standardize(pool: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and scale both matrices with the pool's own statistics."""
    mean = pool.mean(axis=0)
    deviation = pool.std(axis=0)
    deviation[deviation == 0] = 1.0
    return (pool - mean) / deviation, (reference - mean) / deviation


def _row_texts(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """One whitespace-joined string per record, the text view the n-gram scorer reads."""
    return [" ".join(str(v) for v in row) for row in df[columns].astype(str).to_numpy()]


def probe_probabilities(X: np.ndarray, y: np.ndarray, n_classes: int, seed: int
                        ) -> tuple[np.ndarray, str]:
    """Cross-validated probe probabilities in the shared label-code space."""
    proba = np.zeros((len(y), n_classes), dtype=float)

    def fill(rows: np.ndarray, model: LogisticRegression, features: np.ndarray) -> None:
        predicted = model.predict_proba(features)
        for j, code in enumerate(model.classes_):
            proba[rows, int(code)] = predicted[:, j]

    counts = np.bincount(y, minlength=n_classes)
    smallest = counts[counts > 0].min() if (counts > 0).any() else 0
    if smallest >= PROBE_FOLDS and len(np.unique(y)) > 1:
        folds = StratifiedKFold(n_splits=PROBE_FOLDS, shuffle=True, random_state=seed)
        for train, test in folds.split(X, y):
            model = LogisticRegression(max_iter=300, random_state=seed).fit(X[train], y[train])
            fill(test, model, X[test])
        return proba, "cross-validated probe"
    model = LogisticRegression(max_iter=300, random_state=seed).fit(X, y)
    fill(np.arange(len(y)), model, X)
    return proba, "full-fit probe: a class was too small to split"


def select_sample_weight(method: str, dirty: pd.DataFrame, blob_meta,
                         reference_frame: pd.DataFrame, keep_fraction: float = KEEP_FRACTION,
                         seed: int = 0) -> tuple[np.ndarray, np.ndarray, str]:
    """Score the pool with one selection rule and keep its top ``keep_fraction``."""
    assert method in SCORERS, f"unknown selection rule {method!r}; choices: {sorted(SCORERS)}"
    label = blob_meta.label_column
    feats = [f for f in blob_meta.feature_columns
             if f in dirty.columns and f != label and f in reference_frame.columns]
    assert feats, f"{blob_meta.name} shares no feature column with its reference frame"
    if method in NEEDS_LABELS:
        assert blob_meta.task_type == "classification", (
            f"{method} scores a record by its class label, so it needs a classification task, "
            f"not {blob_meta.task_type!r}")

    pool_X, reference_X = _standardize(*ordinal_encode(dirty[feats].astype(str),
                                                       reference_frame[feats].astype(str)))
    n = len(dirty)
    codes, _ = pd.factorize(pd.concat([dirty[label].astype(str),
                                       reference_frame[label].astype(str)], ignore_index=True))
    pool_y, reference_y = codes[:n], codes[n:]
    note = "no probe needed"
    proba = None
    if method in NEEDS_PROBE:
        proba, note = probe_probabilities(pool_X, pool_y, int(codes.max()) + 1, seed)

    keep = max(1, int(round(keep_fraction * n)))
    pool = Pool(X=pool_X, texts=_row_texts(dirty, feats))
    reference = Reference(X=reference_X, y=reference_y, texts=_row_texts(reference_frame, feats))
    scores = np.asarray(SCORERS[method](pool, pool_y, proba, reference, seed, keep), dtype=float)
    assert scores.shape == (n,), f"{method} returned {scores.shape}, expected ({n},)"

    sample_weight = np.zeros(n, dtype=float)
    sample_weight[np.argsort(-scores, kind="stable")[:keep]] = 1.0
    return sample_weight, scores, note


def make_clean(method: str):
    """Build the shared ``clean`` contract for one selection rule."""

    def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
              reference_frame: pd.DataFrame | None = None,
              budget_fraction: float | None = None, seed: int = 0) -> dict:
        """Keep the top-scoring records at weight 1 and delete the rest."""
        assert reference_frame is not None, f"{method} scores the pool against a reference frame"
        keep_fraction = KEEP_FRACTION if budget_fraction is None else 1.0 - float(budget_fraction)
        sample_weight, _scores, note = select_sample_weight(
            method, dirty, blob_meta, reference_frame, keep_fraction, seed)
        return {"repaired": dirty.copy(), "sample_weight": sample_weight,
                "flagged": np.zeros(dirty.shape, dtype=bool),
                "keep_fraction": keep_fraction,
                "note": f"{method} selection, {note}; no cell value written"}

    clean.__doc__ = f"Keep the top-scoring records under the {method} rule; delete the rest."
    return clean
