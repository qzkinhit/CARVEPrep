"""Validate repair candidates using support and margin thresholds."""
from __future__ import annotations

import numpy as np

from carveprep.config.config import CARVEPrepConfig


def gate_passed(support: float, margin: float, cfg: CARVEPrepConfig) -> bool:
    """True when one cell's witness clears both the support and the margin threshold."""
    return bool(support >= cfg.min_fd_support and margin >= cfg.min_fd_margin)


def apply_gate(support: np.ndarray, margin: np.ndarray, cfg: CARVEPrepConfig) -> np.ndarray:
    """Vectorised validation gate over a support / margin matrix pair."""
    support_arr, margin_arr = np.asarray(support, dtype=float), np.asarray(margin, dtype=float)
    assert support_arr.shape == margin_arr.shape, "support and margin must share their shape"
    return (support_arr >= cfg.min_fd_support) & (margin_arr >= cfg.min_fd_margin)
