"""Convert record weights to replay counts or sampled support sets."""
from __future__ import annotations

import numpy as np
import pandas as pd


def support_replay_plan(sample_weight: np.ndarray, max_replay: int = 3) -> np.ndarray:
    """Return the number of times each record appears in the support set."""
    weights = np.asarray(sample_weight, dtype=float).reshape(-1)
    assert weights.size == 0 or weights.min() >= 0.0, "sample weights are non-negative"
    assert max_replay >= 1, "max_replay must allow at least one copy"
    copies = np.clip(np.maximum(1.0, np.floor(weights + 0.5)), 1, max_replay)
    return np.where(weights <= 0.0, 0, copies).astype(int)


def expand_support(X: pd.DataFrame, y: np.ndarray, counts: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Repeat each record ``counts[i]`` times, preserving record order."""
    plan = np.asarray(counts, dtype=int).reshape(-1)
    labels = np.asarray(y).reshape(-1)
    assert plan.size == len(X) == labels.size, "counts, X and y must be aligned"
    positions = np.repeat(np.arange(plan.size), plan)
    return X.iloc[positions].reset_index(drop=True), labels[positions]


def weighted_inclusion_draws(sample_weight: np.ndarray, labels: np.ndarray | None, draws: int,
                             seed: int, min_per_class: int = 2) -> list[np.ndarray]:
    """Draw support indices by weight and enforce the configured minimum per class."""
    weights = np.asarray(sample_weight, dtype=float).reshape(-1)
    assert weights.size == 0 or (weights.min() >= 0.0 and weights.max() <= 1.0), "weights lie in [0,1]"
    assert draws >= 1, "at least one draw"
    positive = weights > 0.0
    if not np.any(weights[positive] < 1.0):
        return [np.flatnonzero(positive)]
    rng = np.random.default_rng(seed)
    label = None if labels is None else np.asarray(labels).reshape(-1)
    out = []
    for _ in range(draws):
        chosen = rng.random(weights.size) < weights
        if label is not None:
            for cls in np.unique(label[positive]):
                pool = np.flatnonzero(positive & (label == cls))
                missing = min_per_class - int(chosen[pool].sum())
                if missing > 0:
                    spare = pool[~chosen[pool]]
                    chosen[spare[np.argsort(-weights[spare], kind="stable")[:missing]]] = True
        out.append(np.flatnonzero(chosen))
    return out


def effective_support_size(sample_weight: np.ndarray) -> float:
    """Kish effective sample size of the weights, reported next to the realized replay size."""
    weights = np.asarray(sample_weight, dtype=float).reshape(-1)
    total = float(weights.sum())
    return 0.0 if total <= 0.0 else total * total / float((weights * weights).sum())
