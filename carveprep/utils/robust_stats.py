"""Estimate robust deviation scores and interpolate over sensor spikes."""
from __future__ import annotations

from carveprep.utils.numeric_canon import safe_to_numeric

import numpy as np
import pandas as pd


def mad_z(values: np.ndarray, mad_scale: float = 1.4826) -> np.ndarray:
    """Robust z-score |v - median| / (mad_scale * MAD), with 0 where undefined."""
    v = np.asarray(values, dtype=float).reshape(-1)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return np.zeros_like(v)
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    # Use the sample standard deviation when the median absolute deviation is near zero.
    std = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    scale = mad * mad_scale if mad > 1e-9 else std
    if scale <= 0:
        return np.zeros_like(v)
    return np.nan_to_num(np.abs(v - med) / scale, nan=0.0, posinf=0.0, neginf=0.0)


def despike_series(
    s: pd.Series,
    robust_z: float = 4.0,
    mad_scale: float = 1.4826,
    min_points: int = 20,
) -> tuple[pd.Series, np.ndarray]:
    """Return the interpolated series and the mask of spikes above the robust z threshold."""
    num = safe_to_numeric(s, errors="coerce")
    spike = np.zeros(len(num), dtype=bool)
    if int(num.notna().sum()) < min_points:
        return num, spike
    z = mad_z(num.to_numpy(dtype=float), mad_scale=mad_scale)
    spike = (z > robust_z) & num.notna().to_numpy()
    clean = num.copy()
    clean[spike] = np.nan
    # Interpolate in record order and fill spikes at both ends.
    filled = clean.interpolate(method="linear", limit_direction="both")
    return filled, spike
