"""Compare candidate and baseline scores with a paired bootstrap."""
from __future__ import annotations

import numpy as np


def paired_bootstrap_gain(cand_rows: np.ndarray, base_rows: np.ndarray,
                          n_boot: int = 200, seed: int = 7) -> tuple[float, float]:
    """Mean paired gain and the probability that the candidate beats the baseline."""
    cand = np.asarray(cand_rows, dtype=float).reshape(-1)
    base = np.asarray(base_rows, dtype=float).reshape(-1)
    assert cand.shape == base.shape, f"paired vectors differ: {cand.shape} vs {base.shape}"
    assert cand.size > 0, "paired_bootstrap_gain needs at least one reference record"
    assert n_boot > 0, f"n_boot must be positive, got {n_boot}"
    diff = cand - base
    rng = np.random.RandomState(seed)
    index = rng.randint(0, diff.size, size=(n_boot, diff.size))
    boots = diff[index].mean(axis=1)
    return float(diff.mean()), float((boots > 0).mean())


def corrected_p_beat(p_beat_min: float, n_candidates: int) -> float:
    """Adjust the win probability threshold for the number of candidates."""
    assert 0.0 < p_beat_min < 1.0, f"p_beat_min must lie in (0,1), got {p_beat_min}"
    return 1.0 - (1.0 - p_beat_min) / max(1, int(n_candidates))


def bootstrap_adopt(gain: float, p_beat: float, margin: float, best_gain: float,
                    p_beat_min: float) -> bool:
    """Require a gain above the margin and current best with sufficient bootstrap support."""
    return bool(gain > max(margin, best_gain) and p_beat >= p_beat_min)
