"""Estimate the optimal cleaning fraction and its bootstrap interval."""
from __future__ import annotations

import numpy as np

from carveprep.core.allocation.budget import fraction_grid, optimal_fraction, quadratic_curve

__all__ = ["fraction_grid", "optimal_fraction", "quadratic_curve",
           "optimal_fraction_ci", "fit_cleaning_curve"]


def optimal_fraction_ci(fractions: np.ndarray, accuracies: np.ndarray, n_boot: int = 1000,
                        seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Bootstrap percentile interval of f*: returns (f_star, lower, upper)."""
    f = np.asarray(fractions, dtype=float).reshape(-1)
    a = np.asarray(accuracies, dtype=float).reshape(-1)
    assert f.shape == a.shape, f"fractions {f.shape} and accuracies {a.shape} must align"
    assert f.size >= 3, f"a quadratic needs at least three observations, got {f.size}"
    assert 0.0 < level < 1.0, f"level must lie in (0,1), got {level}"
    f_star = optimal_fraction(quadratic_curve(f, a)[0])
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        index = rng.integers(0, f.size, size=f.size)
        draws[b] = optimal_fraction(quadratic_curve(f[index], a[index])[0])
    tail = 100.0 * (1.0 - level) / 2.0
    return float(f_star), float(np.percentile(draws, tail)), float(np.percentile(draws, 100.0 - tail))


def fit_cleaning_curve(fractions: np.ndarray, accuracies: np.ndarray, n_boot: int = 1000,
                       seed: int = 0, level: float = 0.95) -> dict:
    """Fit A_T(f) and report coefficients, R^2, the vertex f* and its bootstrap interval."""
    coefficients, r2 = quadratic_curve(np.asarray(fractions, dtype=float),
                                       np.asarray(accuracies, dtype=float))
    f_star, low, high = optimal_fraction_ci(fractions, accuracies, n_boot, seed, level)
    return {"coefficients": coefficients, "r2": float(r2), "f_star": f_star,
            "f_star_low": low, "f_star_high": high, "level": float(level)}
