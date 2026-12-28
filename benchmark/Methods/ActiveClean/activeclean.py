"""Sample records by gradient length and update the classifier with importance weights."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

NAME = "ActiveClean"
LABELING_BUDGET = 20        # Maximum number of labeling calls.
BATCH_SIZE = 5              # Records sampled per update.


def apriori_dirty_records(dirty: pd.DataFrame, fds: list[tuple[str, str]]) -> np.ndarray:
    """Records participating in any FD violation: the candidate set of the a-priori case."""
    violating = np.zeros(len(dirty), dtype=bool)
    for lhs, rhs in fds:
        if lhs not in dirty.columns or rhs not in dirty.columns:
            continue
        pair = dirty[[lhs, rhs]].astype(str)
        for _, group in pair.groupby(lhs):
            if group[rhs].nunique() <= 1:
                continue
            top = group[rhs].value_counts().idxmax()
            violating[group.index[group[rhs].to_numpy() != top]] = True
    return violating


def gradient_lengths(model, features: np.ndarray, y: np.ndarray, task: str) -> np.ndarray:
    """Compute per-record gradient norms for the current model."""
    norms = np.linalg.norm(features, axis=1) + 1e-12
    if task == "classification":
        proba = model.predict_proba(features)
        onehot = np.zeros_like(proba)
        codes = np.clip(y.astype(int), 0, proba.shape[1] - 1)
        onehot[np.arange(len(codes)), codes] = 1.0
        residual = np.linalg.norm(proba - onehot, axis=1)
    else:
        residual = np.abs(model.predict(features) - y)
    return residual * norms


def _encode(dirty: pd.DataFrame, clean_frame: pd.DataFrame,
            feats: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Encode both frames in one shared feature space and standardize them together."""
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(pd.concat([dirty[feats], clean_frame[feats]], axis=0).astype(str))
    dirty_x = np.nan_to_num(encoder.transform(dirty[feats].astype(str)), nan=-1.0)
    clean_x = np.nan_to_num(encoder.transform(clean_frame[feats].astype(str)), nan=-1.0)
    scaler = StandardScaler().fit(np.vstack([dirty_x, clean_x]))
    return scaler.transform(dirty_x), scaler.transform(clean_x)


def _encode_labels(dirty: pd.DataFrame, clean_frame: pd.DataFrame, label: str,
                   task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Label codes of both frames in one class vocabulary (regression: raw floats)."""
    if task == "regression":
        return (pd.to_numeric(dirty[label], errors="coerce").fillna(0.0).to_numpy(),
                pd.to_numeric(clean_frame[label], errors="coerce").fillna(0.0).to_numpy(), None)
    dirty_y, uniques = pd.factorize(dirty[label])
    clean_y = pd.Categorical(clean_frame[label], categories=uniques).codes
    return dirty_y, np.where(clean_y < 0, 0, clean_y), np.arange(len(uniques))


def active_clean(dirty: pd.DataFrame, clean_frame: pd.DataFrame, fds: list[tuple[str, str]],
                 label: str, task: str, feats: list[str], seed: int = 0,
                 budget: int = LABELING_BUDGET, batch_size: int = BATCH_SIZE,
                 oracle_aligned: bool = True) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Run the budgeted loop and return (partially cleaned frame, weights, oracle mask)."""
    assert not oracle_aligned or len(clean_frame) == len(dirty), (
        f"an aligned oracle holds the clean counterpart of every record: "
        f"{len(clean_frame)} clean rows against {len(dirty)} dirty ones")
    n = len(dirty)
    rng = np.random.default_rng(seed)
    candidate = apriori_dirty_records(dirty, fds)
    if not candidate.any():
        candidate = np.ones(n, dtype=bool)

    dirty_x, clean_x = _encode(dirty, clean_frame, feats)
    dirty_y, clean_y, classes = _encode_labels(dirty, clean_frame, label, task)
    single_class = task == "classification" and classes is not None and len(classes) < 2
    if single_class:
        model = None                       # Skip fitting on a single class.
    elif task == "classification":
        model = SGDClassifier(loss="log_loss", warm_start=True, random_state=seed,
                              max_iter=5, tol=None, learning_rate="optimal")
        model.partial_fit(dirty_x, dirty_y, classes=classes)
    else:
        model = SGDRegressor(warm_start=True, random_state=seed, max_iter=5, tol=None,
                             learning_rate="invscaling")
        model.partial_fit(dirty_x, dirty_y)

    oracle_seen = np.zeros(n, dtype=bool)
    sample_weight = np.ones(n, dtype=float)
    remaining = budget
    for _ in range(max(1, budget // batch_size)):
        available = np.flatnonzero(candidate & ~oracle_seen)
        take = min(batch_size, available.size, remaining)
        if take <= 0:
            break
        lengths = (np.ones(available.size) if model is None
                   else gradient_lengths(model, dirty_x[available], dirty_y[available], task))
        probability = (lengths + 1e-12) / (lengths + 1e-12).sum()
        chosen = rng.choice(available, size=take, replace=False, p=probability)
        weight = 1.0 / (available.size * np.clip(probability[np.searchsorted(available, chosen)],
                                                 1e-9, None))
        sample_weight[chosen] = weight / weight.mean()
        oracle_seen[chosen] = True
        remaining -= take
        if model is not None:
            step_weight = sample_weight[chosen]
            oracle_rows = chosen if oracle_aligned else rng.choice(
                len(clean_x), size=take, replace=len(clean_x) < take)
            model.partial_fit(clean_x[oracle_rows], clean_y[oracle_rows],
                              sample_weight=(step_weight / max(1, len(classes)) + 1.0
                                             if task == "classification" else step_weight))
        if remaining <= 0:
            break

    values = dirty.to_numpy(dtype=object).copy()
    if oracle_aligned:
        values[oracle_seen, :] = clean_frame.to_numpy(dtype=object)[oracle_seen, :]
    return pd.DataFrame(values, columns=dirty.columns), sample_weight, oracle_seen
