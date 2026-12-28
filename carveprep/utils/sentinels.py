"""Identify missing values from the dataset sentinel strings."""
from __future__ import annotations

import numpy as np
import pandas as pd

SENTINELS = frozenset({"", "empty", "nan", "none", "null", "?"})


def is_sentinel(v: object) -> bool:
    """True when the cell's string form is one of the missing-value sentinels."""
    return str(v).strip().lower() in SENTINELS


def missing_mask(df: pd.DataFrame) -> np.ndarray:
    """Cell-level (n, d) boolean mask of sentinel (missing) cells."""
    n, d = df.shape
    mask = np.zeros((n, d), dtype=bool)
    for j, col in enumerate(df.columns):
        mask[:, j] = df[col].astype(str).map(is_sentinel).to_numpy()
    return mask
