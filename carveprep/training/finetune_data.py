"""Encode weighted training data and sample the context and query partitions."""
from __future__ import annotations

from carveprep.utils.numeric_canon import safe_to_numeric

import numpy as np
import pandas as pd

from carveprep.utils.encoding import ordinal_encode

MAX_CLASSES = 10   # Class limit of the TabPFN-v2 classifier.


def shared_feature_matrices(*frames: pd.DataFrame) -> list[np.ndarray]:
    """Encode every frame with one vocabulary: numeric columns kept, others ordinal-coded."""
    assert frames, "shared_feature_matrices needs at least one frame"
    cols = list(frames[0].columns)
    for k, frame in enumerate(frames):
        assert list(frame.columns) == cols, f"frame {k} columns {list(frame.columns)} != {cols}"
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(pd.concat([f[c] for f in frames]))]
    categorical = [c for c in cols if c not in numeric]
    codes = ordinal_encode(*[f[categorical] for f in frames]) if categorical else None
    out = []
    for k, frame in enumerate(frames):
        matrix = np.zeros((len(frame), len(cols)), dtype=float)
        for j, col in enumerate(cols):
            if col in numeric:
                matrix[:, j] = safe_to_numeric(frame[col]).to_numpy(dtype=float)
            else:
                matrix[:, j] = codes[k][:, categorical.index(col)]
        out.append(matrix)
    return out


def class_codes(*label_arrays: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Map every label array to contiguous class codes under one shared class vocabulary."""
    assert label_arrays, "class_codes needs at least one label array"
    values = [np.asarray(a).reshape(-1) for a in label_arrays]
    joined = pd.Series(np.concatenate(values))
    n_unique = int(joined.nunique())
    if pd.api.types.is_float_dtype(joined) and n_unique > MAX_CLASSES:
        raise NotImplementedError(
            f"continuous target with {n_unique} distinct values: weighted fine-tuning expects class labels")
    if n_unique > MAX_CLASSES:
        raise ValueError(f"{n_unique} classes exceeds the TabPFN-v2 limit of {MAX_CLASSES}")
    codes, classes = pd.factorize(joined, sort=True)
    offsets = np.cumsum([0] + [len(v) for v in values])
    return [codes[offsets[i]:offsets[i + 1]].astype(np.int64) for i in range(len(values))], classes.to_numpy()


class RecordingSplitter:
    """Record the split indices and sample context records according to their weights."""

    def __init__(self, query_fraction: float, weights: np.ndarray | None = None,
                 seed: int = 0, min_context_per_class: int = 2) -> None:
        assert 0.0 < query_fraction < 1.0, f"query_fraction {query_fraction} must be in (0,1)"
        self.query_fraction = float(query_fraction)
        self.weights = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        self.min_context_per_class = int(min_context_per_class)
        self.rng = np.random.RandomState(seed)
        self.last: tuple[np.ndarray, np.ndarray] | None = None

    def __call__(self, X: np.ndarray, y: np.ndarray, random_state: int | None = None):
        """Return (X_context, X_query, y_context, y_query) and store the two index vectors."""
        n = len(y)
        if self.weights is not None:
            assert self.weights.size == n, f"weights {self.weights.size} != rows {n}"
        rng = self.rng if random_state is None else np.random.RandomState(random_state)
        order = rng.permutation(n)
        n_query = max(1, int(round(self.query_fraction * n)))
        query = order[:n_query]
        rest = order[n_query:]
        assert rest.size > 0, f"query fraction {self.query_fraction} leaves no context rows for n={n}"
        if self.weights is None:
            context = rest
        else:
            context = rest[rng.random_sample(rest.size) < self.weights[rest]]
            context = self._top_up(context, rest, np.asarray(y))
        context, query = np.sort(context), np.sort(query)
        self.last = (context, query)
        return X[context], X[query], y[context], y[query]

    def _top_up(self, context: np.ndarray, rest: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Add high-weight records to meet the context minimum for each class."""
        chosen = set(context.tolist())
        for cls in np.unique(y[rest]):
            pool = rest[y[rest] == cls]
            have = [i for i in pool if i in chosen]
            missing = self.min_context_per_class - len(have)
            if missing <= 0:
                continue
            spare = np.array([i for i in pool if i not in chosen], dtype=int)
            if spare.size == 0:
                continue
            order = spare[np.argsort(-self.weights[spare])][:missing]
            chosen.update(order.tolist())
        return np.array(sorted(chosen), dtype=int)
