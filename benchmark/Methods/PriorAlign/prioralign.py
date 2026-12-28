"""Select cleaning operators by their improvement in the configured objective."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.utils.metrics import paired_rowscores
from carveprep.utils.sentinels import SENTINELS

NAME = "PriorAlign"
MAX_STEPS = 3
OPERATORS = ("impute_missing", "clip_outliers", "delete_duplicates", "canonicalize")
ROBUST_Z = 4.0
MAD_SCALE = 1.4826


def _impute_missing(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Fill sentinel cells with the column median (numeric) or mode (categorical)."""
    out = df.copy()
    for col in feats:
        text = out[col].astype(str)
        missing = text.str.strip().str.lower().isin(SENTINELS)
        if not missing.any():
            continue
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.notna().sum() >= max(3, 0.5 * int((~missing).sum())):
            out.loc[missing, col] = numeric.median()
        else:
            legal = text[~missing]
            if len(legal):
                out.loc[missing, col] = legal.mode().iloc[0]
    return out


def _clip_outliers(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Clip numeric cells beyond a robust z threshold back to the threshold."""
    out = df.copy()
    for col in feats:
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.notna().sum() < 10:
            continue
        median = float(numeric.median())
        mad = float((numeric - median).abs().median())
        scale = mad * MAD_SCALE if mad > 1e-9 else float(numeric.std() or 0.0)
        if scale <= 0:
            continue
        spikes = (numeric - median).abs() / scale > ROBUST_Z
        if spikes.any():
            clipped = numeric.clip(median - ROBUST_Z * scale, median + ROBUST_Z * scale)
            out.loc[spikes, col] = clipped[spikes]
    return out


def _delete_duplicates(df: pd.DataFrame, feats: list[str]) -> np.ndarray | None:
    """Sample weights zeroing exact duplicate records (the first copy is kept)."""
    duplicate = df[feats].astype(str).duplicated(keep="first")
    if not duplicate.any():
        return None
    weight = np.ones(len(df), dtype=float)
    weight[duplicate.to_numpy()] = 0.0
    return weight


def _canonicalize(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Strip unit suffixes and padding where the column is numeric-dominant."""
    out = df.copy()
    for col in feats:
        text = out[col].astype(str).str.strip()
        leading = text.str.extract(r"^([-+]?\d*\.?\d+)")[0]
        parsed = leading.notna()
        if parsed.sum() >= 0.6 * len(text) and (leading[parsed] != text[parsed]).mean() > 0.05:
            out.loc[parsed, col] = leading[parsed]
    return out


def _apply_operator(name: str, df: pd.DataFrame, weight: np.ndarray | None,
                    feats: list[str]) -> tuple[pd.DataFrame, np.ndarray | None, bool]:
    """Apply one operator, returning the new table, weights and whether it changed anything."""
    if name == "delete_duplicates":
        proposed = _delete_duplicates(df, feats)
        if proposed is None:
            return df, weight, False
        return df, proposed if weight is None else np.minimum(weight, proposed), True
    operator = {"impute_missing": _impute_missing, "clip_outliers": _clip_outliers,
                "canonicalize": _canonicalize}[name]
    updated = operator(df, feats)
    return updated, weight, not updated.astype(str).equals(df.astype(str))


def _js_divergence(left: np.ndarray, right: np.ndarray) -> float:
    """Jensen-Shannon divergence between two unnormalized histograms."""
    p = np.asarray(left, dtype=float) + 1e-12
    q = np.asarray(right, dtype=float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log(a / b)))   # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def prior_gap(df: pd.DataFrame, weight: np.ndarray | None, reference: pd.DataFrame,
              feats: list[str]) -> float:
    """Mean per-column Jensen-Shannon gap between the kept records and the reference."""
    keep = np.ones(len(df), dtype=bool) if weight is None else np.asarray(weight) > 0
    gaps: list[float] = []
    for col in feats:
        if col not in reference.columns:
            continue
        left = pd.to_numeric(df[col][keep], errors="coerce")
        right = pd.to_numeric(reference[col], errors="coerce")
        if left.notna().mean() > 0.6 and right.notna().mean() > 0.6:
            low, high = float(min(left.min(), right.min())), float(max(left.max(), right.max()))
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                continue
            bins = np.linspace(low, high, 11)
            gaps.append(_js_divergence(np.histogram(left.dropna(), bins=bins)[0],
                                       np.histogram(right.dropna(), bins=bins)[0]))
        else:
            categories = pd.Index(pd.concat([df[col][keep].astype(str),
                                             reference[col].astype(str)]).unique())
            left_counts = df[col][keep].astype(str).value_counts().reindex(categories).fillna(0)
            right_counts = reference[col].astype(str).value_counts().reindex(categories).fillna(0)
            gaps.append(_js_divergence(left_counts.to_numpy(), right_counts.to_numpy()))
    return float(np.mean(gaps)) if gaps else 0.0


def prior_align(dirty: pd.DataFrame, reference: pd.DataFrame, label: str, task: str,
                feats: list[str], objective: str = "prior"
                ) -> tuple[pd.DataFrame, np.ndarray | None, list[str]]:
    """Greedily sequence at most three operators under the chosen reward."""
    assert objective in ("prior", "downstream"), f"unknown objective {objective!r}"

    def score(table: pd.DataFrame, weight: np.ndarray | None) -> float:
        if objective == "prior":
            return -prior_gap(table, weight, reference, feats)
        rows = paired_rowscores(table, weight, reference, label, task, feats)
        return -np.inf if rows is None else float(np.mean(rows))

    table, weight = dirty.copy(), None
    current = score(table, weight)
    sequence: list[str] = []
    remaining = list(OPERATORS)
    for _ in range(MAX_STEPS):
        best = None
        for operator in remaining:
            proposed, proposed_weight, changed = _apply_operator(operator, table, weight, feats)
            if not changed:
                continue
            value = score(proposed, proposed_weight)
            if best is None or value > best[0]:
                best = (value, operator, proposed, proposed_weight)
        if best is None or best[0] <= current + 1e-9:
            break
        current, operator, table, weight = best
        sequence.append(operator)
        remaining.remove(operator)
    return table, weight, sequence or ["none"]
