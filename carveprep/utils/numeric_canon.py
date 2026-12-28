"""Parse numeric strings and identify candidate format repairs."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from carveprep.utils.sentinels import SENTINELS

_NUM_RE = re.compile(r"-?\d+\.?\d*")


def format_template(v: str) -> str:
    """Collapse digit runs to 'n' so '12.0 oz.' -> 'n oz.' and '12' -> 'n' (bare numeral = 'n')."""
    return _NUM_RE.sub("n", str(v).strip().lower())


def lossless_numeral(v: str) -> str | None:
    """Return a changed canonical value if the cell contains one numeric token."""
    s = str(v).strip()
    tokens = _NUM_RE.findall(s)
    if len(tokens) != 1:
        return None
    num = float(tokens[0])
    canon = str(int(num)) if num.is_integer() else str(num)
    return canon if canon != s else None


def canonical_numeric_column(series: pd.Series) -> pd.Series | None:
    """Propose a numeric rewrite for a column with a dominant numeral format."""
    raw = series.astype(str).str.strip()
    lead = raw.str.extract(r"^(-?\d+\.?\d*)")[0]
    num = pd.to_numeric(lead, errors="coerce")
    if num.notna().mean() < 0.8:
        return None
    suffix = raw.str.replace(r"^-?\d+\.?\d*\s*", "", regex=True).str.strip()
    nz = suffix[suffix.str.len() > 0]
    if len(nz) and (nz.nunique() > 8 or int(nz.str.len().max()) > 6):
        return None
    canon = num.map(lambda v: (int(v) if float(v).is_integer() else float(v)) if pd.notna(v) else None)
    if (canon.astype(str).to_numpy() == raw.to_numpy()).all():
        return None
    return canon


def dominant_template_share(series: pd.Series) -> tuple[str, float]:
    """Most frequent format template of the non-sentinel cells and its share in [0,1]."""
    raw = series.astype(str).str.strip()
    keep = ~raw.str.lower().isin(SENTINELS)
    kept = raw[keep]
    if kept.empty:
        return "", 0.0
    counts = kept.map(format_template).value_counts()
    return str(counts.index[0]), float(counts.iloc[0]) / float(np.sum(counts.to_numpy()))


_ABSURD_EXPONENT = re.compile(r"[eE][+-]?\d{5,}$")


def safe_to_numeric(values, **kwargs) -> pd.Series:
    """Mask extreme exponents before converting values with pandas."""
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return pd.to_numeric(s, **kwargs)
    # Convert mixed object values to strings before applying string operations.
    as_str = s.astype(str)
    poison = as_str.str.contains(_ABSURD_EXPONENT, regex=True, na=False)
    if not bool(poison.any()):
        return pd.to_numeric(s, **kwargs)
    return pd.to_numeric(s.mask(poison), **kwargs)
