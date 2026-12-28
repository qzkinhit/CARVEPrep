"""Fit a quadratic accuracy curve over cleaning fractions and select its maximum."""
from __future__ import annotations

import numpy as np

from carveprep.config import CARVEPrepConfig

_CURVATURE_EPS = 1e-9   # Treat smaller absolute quadratic coefficients as zero.


def quadratic_curve(f: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the least-squares quadratic coefficients and R²."""
    frac = np.asarray(f, dtype=float).reshape(-1)
    acc = np.asarray(a, dtype=float).reshape(-1)
    assert frac.size == acc.size, "f and a must be paired measurements"
    assert frac.size >= 3, "a quadratic curve needs at least three cleaning fractions"
    design = np.stack([np.ones_like(frac), frac, frac * frac], axis=1)
    coef = np.linalg.lstsq(design, acc, rcond=None)[0]
    residual = acc - design @ coef
    ss_res = float(residual @ residual)
    ss_tot = float(((acc - acc.mean()) ** 2).sum())
    r2 = 1.0 if ss_tot <= _CURVATURE_EPS else 1.0 - ss_res / ss_tot
    return coef, r2


def optimal_fraction(coef: np.ndarray) -> float:
    """Closed-form argmax of the fitted curve on [0,1]: the vertex when concave, a boundary otherwise."""
    a0, a1, a2 = (float(v) for v in np.asarray(coef, dtype=float).reshape(-1))
    if a2 < -_CURVATURE_EPS:
        return float(np.clip(-a1 / (2.0 * a2), 0.0, 1.0))
    return 1.0 if a1 + a2 >= 0.0 else 0.0


def curve_shape(coef: np.ndarray) -> str:
    """Name the fitted curve: concave interior optimum, convex edge optimum, or linear."""
    a2 = float(np.asarray(coef, dtype=float).reshape(-1)[2])
    if a2 < -_CURVATURE_EPS:
        return "concave_interior_optimum"
    return "convex_edge_optimum" if a2 > _CURVATURE_EPS else "linear"


def fraction_grid(cfg: CARVEPrepConfig) -> tuple[float, ...]:
    """The cleaning fractions the allocator sweeps when it builds candidate policies."""
    return tuple(float(v) for v in cfg.cleaning_fractions)
