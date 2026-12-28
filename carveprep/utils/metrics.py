"""Measure detection, repair quality and downstream prediction performance."""
from __future__ import annotations

from carveprep.utils.numeric_canon import safe_to_numeric

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from carveprep.utils.encoding import ordinal_encode


def detection_metrics(true_mask: np.ndarray, pred_mask: np.ndarray) -> dict:
    """Cell-level detection precision / recall / F1 of the flagged cells."""
    t = np.asarray(true_mask, dtype=bool).reshape(-1)
    p = np.asarray(pred_mask, dtype=bool).reshape(-1)
    assert t.shape == p.shape, f"mask shape mismatch {t.shape} vs {p.shape}"
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "n_true_errors": int(t.sum())}


def repair_quality(clean: pd.DataFrame, dirty: pd.DataFrame, repaired: pd.DataFrame) -> dict:
    """Count correct repairs and incorrect changes and compute cell-level error rates."""
    c = clean.astype(str).to_numpy()
    d = dirty.astype(str).to_numpy()
    r = repaired.astype(str).to_numpy()
    assert c.shape == d.shape == r.shape, f"shape mismatch clean{c.shape} dirty{d.shape} repaired{r.shape}"
    was_dirty = c != d
    changed = r != d
    now_clean = r == c
    correctly_repaired = int(np.sum(was_dirty & now_clean))
    wrongly_modified = int(np.sum(changed & ~now_clean))
    total_errors = int(was_dirty.sum())
    cells_changed = int(changed.sum())
    return {"correctly_repaired": correctly_repaired,
            "wrongly_modified": wrongly_modified,
            "total_errors": total_errors,
            "cells_changed": cells_changed,
            "edr": (correctly_repaired - wrongly_modified) / total_errors if total_errors else 0.0,
            "mis_rewrite_rate": wrongly_modified / max(cells_changed, 1)}


def redr_metric(clean: pd.DataFrame, dirty: pd.DataFrame, repaired: pd.DataFrame,
                sample_weight: np.ndarray | None = None) -> dict:
    """Compute the fraction of erroneous records corrected or removed."""
    c = clean.astype(str).to_numpy()
    d = dirty.astype(str).to_numpy()
    r = repaired.astype(str).to_numpy()
    assert c.shape == d.shape == r.shape, f"shape mismatch clean{c.shape} dirty{d.shape} repaired{r.shape}"
    dirty_record = (c != d).any(axis=1)
    repaired_dirty_record = (c != r).any(axis=1)
    if sample_weight is None:
        active = np.ones(len(c), dtype=bool)
    else:
        active = np.asarray(sample_weight, dtype=float).reshape(-1) > 0
    n_dirty = int(dirty_record.sum())
    fixed = int((dirty_record & ((~repaired_dirty_record) | ~active)).sum())
    broke = int((~dirty_record & repaired_dirty_record & active).sum())
    return {"redr": (fixed - broke) / n_dirty if n_dirty else 0.0,
            "n_dirty_records": n_dirty, "fixed_records": fixed, "broke_records": broke,
            "residual_dirty_records": int((repaired_dirty_record & active).sum()),
            "kept_records": int(active.sum()), "deleted_records": int((~active).sum())}


def downstream_metric(df: pd.DataFrame, label_column: str, task_type: str,
                      feature_columns: list[str] | None = None,
                      seeds: tuple[int, ...] = (0, 1, 2), test_size: float = 0.3,
                      sample_weight: np.ndarray | None = None) -> dict:
    """Score the prepared table by classification accuracy or negative regression RMSE."""
    assert task_type in ("classification", "regression"), f"unknown task_type {task_type!r}"
    assert len(seeds) > 0, "downstream_metric needs at least one seed"
    feats = feature_columns or [c for c in df.columns if c != label_column]
    X, y = df[feats], df[label_column]
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float).reshape(-1)
    idx = np.arange(len(df))
    scores: list[float] = []
    losses: list[float] = []
    for seed in seeds:
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        Xtr = np.nan_to_num(enc.fit_transform(X.iloc[tr].astype(str)), nan=-1.0)
        Xte = np.nan_to_num(enc.transform(X.iloc[te].astype(str)), nan=-1.0)
        wtr = w[tr] if w is not None else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if task_type == "classification":
                ytr, uniques = pd.factorize(y.iloc[tr])
                yte = pd.Categorical(y.iloc[te], categories=uniques).codes
                yte = np.where(yte < 0, 0, yte)
                clf = LogisticRegression(max_iter=300).fit(Xtr, ytr, sample_weight=wtr)
                scores.append(float(accuracy_score(yte, clf.predict(Xte))))
                losses.append(float(log_loss(yte, clf.predict_proba(Xte),
                                             labels=list(range(len(uniques))))))
            else:
                ytr = safe_to_numeric(y.iloc[tr], errors="coerce").fillna(0.0).to_numpy()
                yte = safe_to_numeric(y.iloc[te], errors="coerce").fillna(0.0).to_numpy()
                reg = LinearRegression().fit(Xtr, ytr, sample_weight=wtr)
                rmse = float(root_mean_squared_error(yte, reg.predict(Xte)))
                scores.append(-rmse)
                losses.append(rmse)
    return {"score": float(np.mean(scores)), "std": float(np.std(scores)),
            "loss": float(np.mean(losses)),
            "metric": "acc" if task_type == "classification" else "neg_rmse", "n_seeds": len(scores)}


def paired_rowscores(train_df: pd.DataFrame, train_weight: np.ndarray | None,
                     reference_df: pd.DataFrame, label: str, task: str,
                     feats: list[str] | None = None) -> np.ndarray | None:
    """Fit a weighted probe on the candidate and score each reference record."""
    assert task in ("classification", "regression"), f"unknown task {task!r}"
    feats = [f for f in (feats or list(train_df.columns))
             if f in train_df.columns and f != label and f in reference_df.columns]
    if not feats or label not in train_df.columns or label not in reference_df.columns:
        return None
    Xt, Xv = ordinal_encode(train_df[feats].astype(str), reference_df[feats].astype(str))
    if train_weight is None:
        keep, w_kept = np.ones(len(train_df), dtype=bool), None
    else:
        keep = np.asarray(train_weight, dtype=float).reshape(-1) > 0
        if int(keep.sum()) < 5:
            return None
        w_kept = np.asarray(train_weight, dtype=float).reshape(-1)[keep]
    Xt = Xt[keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task == "regression":
            yt = safe_to_numeric(train_df[label], errors="coerce").fillna(0.0).to_numpy()[keep]
            yv = safe_to_numeric(reference_df[label], errors="coerce").fillna(0.0).to_numpy()
            model = LinearRegression().fit(Xt, yt, sample_weight=w_kept)
            return -((model.predict(Xv) - yv) ** 2)
        yt = train_df[label].astype(str).to_numpy()[keep]
        if len(set(yt)) < 2:
            return None
        yv = reference_df[label].astype(str).to_numpy()
        model = LogisticRegression(max_iter=200).fit(Xt, yt, sample_weight=w_kept)
        return (model.predict(Xv) == yv).astype(float)
