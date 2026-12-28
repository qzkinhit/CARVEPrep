"""Estimate the conditional entropy of each functional dependency."""
from __future__ import annotations

import numpy as np
import pandas as pd


def column_entropy(values: pd.Series) -> float:
    """Plug-in Shannon entropy of a column's value distribution, in nats."""
    probs = values.astype(str).value_counts(normalize=True).to_numpy(dtype=float)
    probs = probs[probs > 0]
    return float(-(probs * np.log(probs)).sum())


def conditional_entropy(df: pd.DataFrame, fds: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
    """H(rhs | lhs) in nats for every FD, as the group-size weighted mean group entropy."""
    n = max(len(df), 1)
    out: dict[tuple[str, str], float] = {}
    for lhs, rhs in fds:
        assert lhs in df.columns and rhs in df.columns, f"FD {lhs!r}->{rhs!r} names a column outside the table"
        total = 0.0
        for _, group in df.groupby(df[lhs].astype(str), sort=False)[rhs]:
            total += len(group) / n * column_entropy(group)
        out[(lhs, rhs)] = total
    return out


def entropy_gate(df: pd.DataFrame, fds: list[tuple[str, str]], tau: float) -> list[tuple[str, str]]:
    """Keep the FDs whose H(rhs | lhs) is at most ``tau`` nats."""
    entropies = conditional_entropy(df, fds)
    return [fd for fd in fds if entropies[fd] <= tau]
