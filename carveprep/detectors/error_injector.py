"""Inject controlled errors into tables and track the affected cells."""
from __future__ import annotations

from carveprep.utils.numeric_canon import safe_to_numeric

import numpy as np
import pandas as pd

ERROR_TYPES = ("typo", "unit_inconsistency", "fd_violation", "cross_column_dependency",
               "near_duplicate", "heavy_outlier", "selection_bias", "missing", "label_noise")
RECORD_PRESERVING = tuple(t for t in ERROR_TYPES if t not in {"near_duplicate", "selection_bias"})

MISSING_SENTINEL = ""        # the MISSING channel's sentinel (carveprep.utils.sentinels)
UNIT_FACTORS = (100.0, 1000.0, 0.001)
OUTLIER_SIGMAS = 6.0
NUMERIC_COERCE_SHARE = 0.8   # Minimum share of parseable numbers for a numeric column.


def _empty_mask(df: pd.DataFrame) -> pd.DataFrame:
    """All-False cell mask shaped like the table."""
    return pd.DataFrame(False, index=df.index, columns=df.columns)


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    """Columns whose values parse as numbers, including string-typed numeric columns."""
    return [c for c in df.columns
            if safe_to_numeric(df[c], errors="coerce").notna().mean() >= NUMERIC_COERCE_SHARE]


def text_columns(df: pd.DataFrame) -> list[str]:
    """Return text columns that fall below the numeric threshold."""
    numeric = set(_numeric_columns(df))
    return [c for c in df.columns if c not in numeric
            and (df[c].dtype == object or pd.api.types.is_string_dtype(df[c]))]


def feature_dependencies(frame: pd.DataFrame, fds: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Declared feature dependencies whose RHS can take a different observed value."""
    return [(lhs, rhs) for lhs, rhs in fds
            if lhs in frame.columns and rhs in frame.columns and frame[rhs].nunique() >= 2]


def hostable(spec: dict[str, float], frame: pd.DataFrame,
             fds: list[tuple[str, str]]) -> dict[str, float]:
    """Select error families supported by the feature types and declared dependencies."""
    kept = dict(spec)
    if not feature_dependencies(frame, fds):
        kept.pop("fd_violation", None)
    if not text_columns(frame):
        kept.pop("typo", None)
    return kept


def _widen(dirty: pd.DataFrame, columns: list[str]) -> None:
    """Widen columns to object dtype in place so a foreign value can be written into single cells."""
    for col in columns:
        dirty[col] = dirty[col].astype(object)


def _pick_rows(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """A random subset of ``rate * n`` distinct record positions."""
    return rng.choice(n, size=int(rate * n), replace=False)


def _perturb(s: str, rng: np.random.Generator) -> str:
    """One character-level edit: substitute, delete, insert or swap."""
    if len(s) == 0:
        return s
    op = rng.choice(["sub", "del", "ins", "swap"])
    i = int(rng.integers(0, len(s)))
    letter = chr(int(rng.integers(97, 123)))
    if op == "del" and len(s) > 1:
        return s[:i] + s[i + 1:]
    if op == "ins":
        return s[:i] + letter + s[i:]
    if op == "swap" and i + 1 < len(s):
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s[:i] + letter + s[i + 1:]


def _scatter(dirty, mask, cols, rate, rng, write) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply ``write(old_value)`` to ``rate * n * len(cols)`` uniformly drawn cells of ``cols``."""
    locs = [int(dirty.columns.get_loc(c)) for c in cols]
    for _step in range(int(rate * len(dirty) * len(cols))):
        r, c = int(rng.integers(0, len(dirty))), int(rng.choice(locs))
        dirty.iat[r, c] = write(dirty.iat[r, c])
        mask.iat[r, c] = True
    return dirty, mask


def _replace_with_other(dirty, mask, col, rate, rng, observed) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Overwrite ``rate * n`` cells of one column with a different observed value of that column."""
    loc = int(dirty.columns.get_loc(col))
    for r in _pick_rows(len(dirty), rate, rng):
        alternatives = [v for v in observed if v != dirty.iat[int(r), loc]]
        if alternatives:
            dirty.iat[int(r), loc] = alternatives[int(rng.integers(0, len(alternatives)))]
            mask.iat[int(r), loc] = True
    return dirty, mask


def _inject_typo(df, dirty, mask, rate, rng, **_):
    """Character-level edits scattered over the text columns."""
    cols = text_columns(df)
    assert cols, "typo injection needs at least one text column"
    return _scatter(dirty, mask, cols, rate, rng, lambda v: _perturb(str(v), rng))


def _inject_missing(df, dirty, mask, rate, rng, label_column=None, **_):
    """Replace sampled feature values with the missing-value sentinel."""
    cols = [c for c in df.columns if c != label_column]
    assert cols, "missing injection needs at least one non-label column"
    _widen(dirty, cols)
    return _scatter(dirty, mask, cols, rate, rng, lambda _v: MISSING_SENTINEL)


def _inject_unit_inconsistency(df, dirty, mask, rate, rng, target_col=None, **_):
    """A numeric column recorded in the wrong unit on a subset of records."""
    cols = _numeric_columns(df)
    assert cols, "unit_inconsistency injection needs a numeric column"
    col = target_col or str(rng.choice(cols))
    _widen(dirty, [col])
    idx = _pick_rows(len(df), rate, rng)
    factor = float(rng.choice(UNIT_FACTORS))
    dirty.loc[dirty.index[idx], col] = safe_to_numeric(df[col], errors="coerce").to_numpy(float)[idx] * factor
    mask.loc[mask.index[idx], col] = True
    return dirty, mask


def _inject_heavy_outlier(df, dirty, mask, rate, rng, target_col=None, **_):
    """Push a numeric column into its far tail, mean +- 6 sigma."""
    cols = _numeric_columns(df)
    assert cols, "heavy_outlier injection needs a numeric column"
    col = target_col or str(rng.choice(cols))
    _widen(dirty, [col])
    numeric = safe_to_numeric(df[col], errors="coerce")
    mu, sigma = float(numeric.mean()), float(numeric.std() or 1.0)
    idx = _pick_rows(len(df), rate, rng)
    dirty.loc[dirty.index[idx], col] = mu + rng.choice([1.0, -1.0], size=len(idx)) * OUTLIER_SIGMAS * sigma
    mask.loc[mask.index[idx], col] = True
    return dirty, mask


def _inject_fd_violation(df, dirty, mask, rate, rng, fd=None, **_):
    """Substitute another observed value in a dependency's right-hand column."""
    if fd is None:
        cols = text_columns(df)
        assert len(cols) >= 2, "fd_violation injection needs an FD or two text columns"
        fd = (cols[0], cols[1])
    if fd[1] not in df.columns:
        return dirty, mask
    observed = df[fd[1]].dropna().unique().tolist()
    assert len(observed) >= 2, f"column {fd[1]!r} has fewer than two observed values"
    _widen(dirty, [fd[1]])
    return _replace_with_other(dirty, mask, fd[1], rate, rng, observed)


def _inject_cross_column_dependency(df, dirty, mask, rate, rng, **_):
    """Break the soft dependency between the numeric columns and the first categorical one."""
    numeric, text = _numeric_columns(df), text_columns(df)
    assert numeric and text, "cross_column_dependency injection needs a numeric and a text column"
    observed = df[text[0]].dropna().unique().tolist()
    assert len(observed) >= 2, f"column {text[0]!r} has fewer than two observed values"
    _widen(dirty, [text[0]])
    return _replace_with_other(dirty, mask, text[0], rate, rng, observed)


def _inject_label_noise(df, dirty, mask, rate, rng, label_column=None, **_):
    """Replace sampled labels with a different observed class."""
    assert label_column is not None, "label_noise injection requires label_column"
    classes = df[label_column].dropna().unique().tolist()
    assert len(classes) >= 2, f"label column {label_column!r} has fewer than two observed classes"
    _widen(dirty, [label_column])
    return _replace_with_other(dirty, mask, label_column, rate, rng, classes)


def _inject_near_duplicate(df, dirty, mask, rate, rng, **_):
    """Append perturbed copies of sampled records and mark their cells."""
    idx = _pick_rows(len(df), rate, rng)
    if idx.size == 0:
        return dirty, mask
    copies = dirty.iloc[idx].copy()
    for c in text_columns(df):
        copies[c] = copies[c].astype(str).map(lambda s: _perturb(s, rng))
    dirty = pd.concat([dirty, copies], ignore_index=True)
    mask = pd.concat([mask, pd.DataFrame(True, index=range(len(copies)), columns=df.columns)],
                     ignore_index=True)
    return dirty, mask


def _inject_selection_bias(df, dirty, mask, rate, rng, target_col=None, **_):
    """Drop records away from the modal category, skewing the marginal distribution."""
    cats = [c for c in text_columns(df) if df[c].nunique() < max(2, len(df) / 2)]
    assert cats, "selection_bias injection needs a low-cardinality categorical column"
    col = target_col or cats[0]
    keep = (df[col] == df[col].mode().iloc[0]).to_numpy() | (rng.random(len(df)) > rate)
    dirty = dirty.loc[keep].reset_index(drop=True)
    return dirty, _empty_mask(dirty)


_INJECTORS = {"typo": _inject_typo, "unit_inconsistency": _inject_unit_inconsistency,
              "fd_violation": _inject_fd_violation,
              "cross_column_dependency": _inject_cross_column_dependency,
              "near_duplicate": _inject_near_duplicate, "heavy_outlier": _inject_heavy_outlier,
              "selection_bias": _inject_selection_bias, "missing": _inject_missing,
              "label_noise": _inject_label_noise}


def inject(df: pd.DataFrame, error_type: str, rate: float, seed: int = 0,
           fd: tuple[str, str] | None = None, target_col: str | None = None,
           label_column: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the table and cell mask after injecting one error type."""
    assert error_type in ERROR_TYPES, f"unknown error_type {error_type!r}; choices {ERROR_TYPES}"
    assert 0.0 <= rate <= 1.0, "rate must be in [0,1]"
    dirty, mask = df.copy(), _empty_mask(df)
    if rate == 0.0 or len(df) == 0:
        return dirty, mask
    dirty, mask = _INJECTORS[error_type](df, dirty, mask, rate, np.random.default_rng(seed),
                                         fd=fd, target_col=target_col, label_column=label_column)
    if error_type in RECORD_PRESERVING:
        # Compare the resulting cells with the input to identify changes.
        mask = pd.DataFrame(dirty.astype(str).to_numpy() != df.astype(str).to_numpy(),
                            index=df.index, columns=df.columns)
    return dirty, mask


def inject_mixture(df: pd.DataFrame, spec: dict[str, float], seed: int = 0,
                   fds: list[tuple[str, str]] | None = None,
                   label_column: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply record-preserving errors in sequence and return the combined mask."""
    unknown = [t for t in spec if t not in RECORD_PRESERVING]
    assert not unknown, f"inject_mixture only mixes record-preserving types; got {unknown}"
    dirty = df.copy()
    for step, (error_type, rate) in enumerate(sorted(spec.items())):
        targets = feature_dependencies(df, fds) if error_type == "fd_violation" and fds else [None]
        assert targets, "fd_violation mixture needs an applicable feature dependency"
        for k, fd in enumerate(targets):
            dirty, _ = inject(dirty, error_type, rate / len(targets), seed + 100 * step + k,
                              fd=fd, label_column=label_column)
    mask = pd.DataFrame(dirty.astype(str).to_numpy() != df.astype(str).to_numpy(),
                        index=df.index, columns=df.columns)
    return dirty, mask
