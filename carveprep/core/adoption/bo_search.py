"""Search allocation parameters using a Gaussian process and an upper confidence bound."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

KNOBS = ("cleaning_fraction", "downweight_slope", "min_weight")


@dataclass(frozen=True)
class BOResult:
    """Evaluated allocation parameters and their probe score."""
    knobs: tuple[float, ...]
    score: float


def gp_ucb_search(evaluate, bounds: np.ndarray, n_init: int, n_total: int, beta: float,
                  seed: int, candidates_per_step: int = 512) -> list[BOResult]:
    """Maximize the probe score within the parameter bounds using GP-UCB."""
    bounds = np.asarray(bounds, dtype=float)
    assert bounds.shape == (len(KNOBS), 2) and (bounds[:, 1] > bounds[:, 0]).all(), f"bad bounds {bounds!r}"
    assert 1 <= n_init <= n_total, f"need 1 <= n_init <= n_total, got {n_init}, {n_total}"
    sobol = qmc.Sobol(d=len(KNOBS), scramble=True, seed=seed)
    unit = sobol.random(n_init)
    design = qmc.scale(unit, bounds[:, 0], bounds[:, 1])
    results: list[BOResult] = []

    def record(x: np.ndarray) -> None:
        value = evaluate(tuple(float(v) for v in x))
        floor = min((r.score for r in results), default=0.0)
        results.append(BOResult(knobs=tuple(float(v) for v in x), score=float(value) if value is not None else floor))

    for x in design:
        record(x)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(len(KNOBS)) * 0.3,
                                                         length_scale_bounds=(1e-2, 1e1), nu=2.5) \
        + WhiteKernel(1e-4, (1e-6, 1e-1))
    while len(results) < n_total:
        X = (np.array([r.knobs for r in results]) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        y = np.array([r.score for r in results])
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed).fit(X, y)
        pool = qmc.Sobol(d=len(KNOBS), scramble=True, seed=seed + len(results)).random(candidates_per_step)
        mean, std = gp.predict(pool, return_std=True)
        best = int(np.argmax(mean + np.sqrt(beta) * std))
        record(qmc.scale(pool[best:best + 1], bounds[:, 0], bounds[:, 1])[0])
    return results


def top_knobs(results: list[BOResult], k: int, min_distance: float = 0.05) -> list[BOResult]:
    """Return the top points separated by at least ``min_distance`` in the unit box."""
    ordered = sorted(results, key=lambda r: r.score, reverse=True)
    chosen: list[BOResult] = []
    for result in ordered:
        if all(np.max(np.abs(np.array(result.knobs) - np.array(c.knobs))) >= min_distance for c in chosen):
            chosen.append(result)
        if len(chosen) == k:
            break
    return chosen
