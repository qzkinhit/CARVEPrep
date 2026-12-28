"""Assign evidence tiers to dependency violations and missing values."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config.config import ErrorType, EvidenceTier, CARVEPrepConfig
from carveprep.core.evidence.validation_gate import gate_passed
from carveprep.core.signals.structural_evidence import group_majority_stats
from carveprep.utils.sentinels import missing_mask

_IN_TIER_CEILING = 0.999   # Keep the combined score below the next tier.


def tier_value(tier: EvidenceTier, strength: float) -> float:
    """Tier code plus its in-tier strength, kept inside the half-open band [tier, tier + 1)."""
    return float(tier) + float(np.clip(strength, 0.0, 1.0)) * _IN_TIER_CEILING


def undirected_witness(total: float, top: float, second: float) -> bool:
    """Check for a tie between the two most frequent observed values."""
    return bool(total >= 2 and second > 0 and top <= second)


def directed_witness(total: float, top: float, second: float, cfg: CARVEPrepConfig) -> bool:
    """Check group size, a unique leading value, support and margin."""
    if total < cfg.min_witness_group or top <= second:
        return False
    return gate_passed(top / total, (top - second) / total, cfg)


def _pair_counts(df: pd.DataFrame, lhs: str, rhs: str) -> dict[tuple[str, str], float]:
    """Occurrences of each (lhs value, rhs value) pair, for the minority excess term."""
    frame = pd.DataFrame({"l": df[lhs].astype(str), "r": df[rhs].astype(str)})
    return {(str(l), str(r)): float(c) for (l, r), c in frame.groupby(["l", "r"], sort=False).size().items()}


def witness_tiers(
    df: pd.DataFrame,
    fds: list[tuple[str, str]],
    cfg: CARVEPrepConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flag all observed dependent values on a tie for first, otherwise only nonleaders."""
    n, d = df.shape
    col_loc = {c: i for i, c in enumerate(df.columns)}
    tier = np.zeros((n, d), dtype=float)
    candidate = np.full((n, d), None, dtype=object)
    gate = np.zeros((n, d), dtype=bool)
    error_type = np.zeros((n, d), dtype=np.int8)
    missing = missing_mask(df)
    as_str = df.astype(str)

    for lhs, rhs in fds:
        assert lhs in col_loc and rhs in col_loc, f"FD {lhs!r}->{rhs!r} names a column outside the table"
        j = col_loc[rhs]
        stats = group_majority_stats(df, lhs, rhs, exclude_sentinels=True)
        pairs = _pair_counts(df, lhs, rhs)
        lhs_values = as_str[lhs].to_numpy(dtype=object)
        own_values = as_str[rhs].to_numpy(dtype=object)
        for r in range(n):
            group = stats.get(str(lhs_values[r]))
            if group is None:
                continue          # Skip groups with missing dependent values throughout.
            total, top, second, top_value = group
            if total < 2:
                continue          # Skip groups with a single observation.
            if undirected_witness(total, top, second):
                if not missing[r, j]:
                    if error_type[r, j] == ErrorType.NONE:
                        error_type[r, j] = ErrorType.FD_VIOLATION
                    tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.UNDIRECTED_WITNESS, 0.0))
                continue
            support = top / total
            directed = directed_witness(total, top, second, cfg)
            if missing[r, j]:
                if error_type[r, j] == ErrorType.NONE:
                    error_type[r, j] = ErrorType.MISSING
                tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.UNDIRECTED_WITNESS, support))
                if directed and not gate[r, j]:
                    candidate[r, j], gate[r, j] = top_value, True
                    tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.DIRECTED_WITNESS, support))
            elif own_values[r] != top_value:
                excess = max((top - pairs.get((str(lhs_values[r]), str(own_values[r])), 0.0)) / total, 0.0)
                if error_type[r, j] in (ErrorType.NONE, ErrorType.MISSING):
                    error_type[r, j] = ErrorType.FD_VIOLATION
                tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.UNDIRECTED_WITNESS, excess))
                if directed and not gate[r, j]:
                    candidate[r, j], gate[r, j] = top_value, True
                    tier[r, j] = max(tier[r, j],
                                     tier_value(EvidenceTier.DIRECTED_WITNESS, 0.5 * (support + excess)))

    # Mark missing cells without an FD witness as suspects without proposing a repair.
    orphan = missing & (error_type == ErrorType.NONE)
    error_type[orphan] = ErrorType.MISSING
    tier[orphan] = np.maximum(tier[orphan], float(EvidenceTier.UNDIRECTED_WITNESS))
    return tier, candidate, gate, error_type


def mask_fd_on_suspect_lhs(df: pd.DataFrame, fds: list[tuple[str, str]], tier: np.ndarray,
                           candidate: np.ndarray, gate: np.ndarray,
                           error_type: np.ndarray) -> np.ndarray:
    """Block FD-violation repairs for suspect determinants, leaving missing-value fills intact."""
    col_loc = {c: i for i, c in enumerate(df.columns)}
    suspect = ((np.asarray(tier, dtype=float) >= float(EvidenceTier.UNDIRECTED_WITNESS))
               | (np.asarray(error_type) != int(ErrorType.NONE)))
    withdrawn = np.zeros(np.asarray(gate).shape, dtype=bool)
    for lhs, rhs in fds:
        assert lhs in col_loc and rhs in col_loc, f"FD {lhs!r}->{rhs!r} names a column outside the table"
        i, j = col_loc[lhs], col_loc[rhs]
        withdrawn[:, j] |= (suspect[:, i] & np.asarray(gate, dtype=bool)[:, j]
                            & (np.asarray(error_type)[:, j] == int(ErrorType.FD_VIOLATION)))
    for r, j in np.argwhere(withdrawn):
        gate[r, j], candidate[r, j] = False, None
        if tier[r, j] >= float(EvidenceTier.DIRECTED_WITNESS):
            tier[r, j] -= 1.0   # Preserve the violation indicator.
    return withdrawn
