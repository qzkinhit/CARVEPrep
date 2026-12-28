"""Combine e-values and calculate the adoption threshold."""
from __future__ import annotations

from typing import Iterable

import numpy as np

from carveprep.core.adoption.certified_rule import betting_evalue

__all__ = ["betting_evalue", "evalue_product", "ville_threshold"]


def evalue_product(evalues: Iterable[float]) -> float:
    """Multiply independent e-values."""
    values = np.asarray(list(evalues), dtype=float)
    assert values.size > 0, "evalue_product needs at least one e-value"
    assert np.all(values >= 0.0), f"e-values must be non-negative, got {values.min()}"
    return float(np.exp(min(float(np.sum(np.log(np.maximum(values, 1e-300)))), 500.0)))


def ville_threshold(delta: float, n_candidates: int = 1) -> float:
    """Threshold ``n_candidates / delta`` an e-value must clear to reject at level ``delta``."""
    assert 0.0 < delta < 1.0, f"delta must lie in (0,1), got {delta}"
    assert n_candidates >= 1, f"n_candidates must be >= 1, got {n_candidates}"
    return float(n_candidates) / float(delta)
