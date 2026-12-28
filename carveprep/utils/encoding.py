"""Apply a shared numeric and categorical encoding across data frames."""
from __future__ import annotations

from carveprep.utils.numeric_canon import safe_to_numeric

import numpy as np
import pandas as pd

NUMERIC_SHARE = 0.6    # Minimum numeric share among observed values.
MISSING_TOKENS = {"", "nan", "none", "null", "empty", "?"}


def _numeric_view(series: pd.Series) -> pd.Series:
    """Float view of a string column, with separators and currency stripped and missing tokens as NaN."""
    text = series.astype(str).str.strip()
    text = text.where(~text.str.lower().isin(MISSING_TOKENS), other=np.nan)
    cleaned = text.str.replace(r"[,\s$€£%]", "", regex=True)
    return safe_to_numeric(cleaned, errors="coerce")


def is_numeric_column(*columns: pd.Series) -> bool:
    """Check the numeric share of nonmissing values across the input columns."""
    values = pd.concat([c.astype(str) for c in columns], ignore_index=True)
    present = values[~values.str.strip().str.lower().isin(MISSING_TOKENS)]
    if len(present) == 0:
        return False
    parsed = _numeric_view(present)
    return bool(parsed.notna().mean() >= NUMERIC_SHARE)


def ordinal_encode(train_X: pd.DataFrame, *others: pd.DataFrame) -> list[np.ndarray]:
    """Encode numeric values as floats and share a categorical vocabulary across frames."""
    cols = list(train_X.columns)
    frames = [train_X, *others]
    for k, frame in enumerate(frames):
        assert list(frame.columns) == cols, f"frame {k} columns {list(frame.columns)} != {cols}"
    out = [np.zeros((len(frame), len(cols)), dtype=float) for frame in frames]
    for j, col in enumerate(cols):
        columns = [frame[col] for frame in frames]
        if is_numeric_column(*columns):
            views = [_numeric_view(c) for c in columns]
            fill = float(np.nanmedian(views[0].to_numpy(dtype=float))) if views[0].notna().any() else 0.0
            for k, view in enumerate(views):
                out[k][:, j] = view.fillna(fill).to_numpy(dtype=float)
            continue
        as_str = [c.astype(str) for c in columns]
        vocabulary = {v: i for i, v in enumerate(pd.Index(pd.concat(as_str).unique()))}
        for k, series in enumerate(as_str):
            out[k][:, j] = series.map(vocabulary).to_numpy(dtype=float)
    return out
