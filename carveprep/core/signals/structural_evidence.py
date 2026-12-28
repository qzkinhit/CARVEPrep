"""Measure structural evidence from dependency groups and duplicate records."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.utils.normalize import clip_to_01
from carveprep.utils.sentinels import is_sentinel

_EMPTY_GROUP: tuple[float, float, float, str] = (0.0, 0.0, 0.0, "")


def group_majority_stats(
    df: pd.DataFrame,
    lhs: str,
    rhs: str,
    exclude_sentinels: bool = True,
) -> dict[str, tuple[float, float, float, str]]:
    """Return the group size, first two counts and most frequent dependent value by determinant."""
    assert lhs in df.columns and rhs in df.columns, f"FD {lhs!r}->{rhs!r} names a column outside the table"
    lhs_str, rhs_str = df[lhs].astype(str), df[rhs].astype(str)
    if exclude_sentinels:
        # Exclude missing dependent values from the group counts.
        keep = ~rhs_str.map(is_sentinel)
        lhs_str, rhs_str = lhs_str[keep], rhs_str[keep]
    stats: dict[str, tuple[float, float, float, str]] = {}
    for lhs_val, group in pd.DataFrame({"l": lhs_str, "r": rhs_str}).groupby("l", sort=False)["r"]:
        counts = group.value_counts()
        total, top = float(counts.sum()), float(counts.iloc[0])
        second = float(counts.iloc[1]) if len(counts) > 1 else 0.0
        stats[str(lhs_val)] = (total, top, second, str(counts.index[0]))
    return stats


def broadcast_group_stats(
    keys: pd.Series,
    stats: dict[str, tuple[float, float, float, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand group statistics to one entry per record: (total, top, second, top_value)."""
    rows = [stats.get(k, _EMPTY_GROUP) for k in keys.astype(str)]
    total = np.array([r[0] for r in rows], dtype=float)
    top = np.array([r[1] for r in rows], dtype=float)
    second = np.array([r[2] for r in rows], dtype=float)
    top_value = np.array([r[3] for r in rows], dtype=object)
    return total, top, second, top_value


def fd_violation_matrix(df: pd.DataFrame, fds: list[tuple[str, str]]) -> np.ndarray:
    """(n, d) FD violation strength: minority cells carry the group's mismatch fraction."""
    out = np.zeros(df.shape, dtype=float)
    col_loc = {c: i for i, c in enumerate(df.columns)}
    for lhs, rhs in fds:
        stats = group_majority_stats(df, lhs, rhs, exclude_sentinels=False)
        total, top, second, top_value = broadcast_group_stats(df[lhs], stats)
        own = df[rhs].astype(str).to_numpy(dtype=object)
        mismatch = (second > 0) & (own != top_value)
        strength = np.where(mismatch & (total > 0), (total - top) / np.maximum(total, 1.0), 0.0)
        j = col_loc[rhs]
        out[:, j] = np.maximum(out[:, j], strength)
    return out


def dependency_centrality(columns: list[str], fds: list[tuple[str, str]]) -> np.ndarray:
    """Scale column dependency counts by the largest count."""
    counts = {c: 0.0 for c in columns}
    for lhs, rhs in fds:
        for col in (lhs, rhs):
            if col in counts:
                counts[col] += 1.0
    arr = np.array([counts[c] for c in columns], dtype=float)
    return arr / (arr.max() + 1e-9)


def duplicate_cost(df: pd.DataFrame) -> np.ndarray:
    """Per-record near-duplicate indicator: 1.0 when the record's string form repeats."""
    joined = df.astype(str).agg(" ".join, axis=1).str.lower()
    return joined.duplicated(keep=False).to_numpy().astype(float)


def structural_evidence(df: pd.DataFrame, fds: list[tuple[str, str]]) -> np.ndarray:
    """(n, d) structural evidence in [0,1]: violation x (1 + centrality) plus duplicate cost."""
    fds = list(fds)
    violation = fd_violation_matrix(df, fds) if fds else np.zeros(df.shape, dtype=float)
    centrality = dependency_centrality(list(df.columns), fds) if fds else np.zeros(df.shape[1], dtype=float)
    duplicate = duplicate_cost(df)
    cell = violation * (1.0 + centrality[None, :]) + 0.3 * duplicate[:, None]
    return clip_to_01(cell)


def fd_majority_evidence(
    df: pd.DataFrame,
    fds: list[tuple[str, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute support, margin, successes and trials from each cell's dependency groups."""
    support = np.zeros(df.shape, dtype=float)
    margin = np.zeros(df.shape, dtype=float)
    successes = np.zeros(df.shape, dtype=float)
    trials = np.zeros(df.shape, dtype=float)
    col_loc = {c: i for i, c in enumerate(df.columns)}
    for lhs, rhs in fds:
        stats = group_majority_stats(df, lhs, rhs, exclude_sentinels=True)
        total, top, second, _ = broadcast_group_stats(df[lhs], stats)
        seen = total > 0
        j = col_loc[rhs]
        support[seen, j] = top[seen] / total[seen]
        margin[seen, j] = (top[seen] - second[seen]) / total[seen]
        successes[:, j] = top
        trials[:, j] = total
    return clip_to_01(support), clip_to_01(margin), successes, trials
