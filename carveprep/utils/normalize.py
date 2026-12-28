"""Rescale or clip scores to the unit interval."""
from __future__ import annotations

import numpy as np


def normalize_to_01(value: np.ndarray) -> np.ndarray:
    """Apply min-max scaling and return zeros for constant or non-finite bounds."""
    arr = np.asarray(value, dtype=float)
    if arr.size == 0:
        return arr
    mn, mx = float(np.nanmin(arr)), float(np.nanmax(arr))
    if not np.isfinite(mn) or not np.isfinite(mx) or mx - mn < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - mn) / (mx - mn)


def clip_to_01(value: np.ndarray) -> np.ndarray:
    """Clip to [0,1], mapping nan to 0, +inf to 1 and -inf to 0."""
    arr = np.asarray(value, dtype=float)
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
