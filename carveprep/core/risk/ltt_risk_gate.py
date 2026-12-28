"""Select repair thresholds using fixed-sequence tests on calibration data."""
from __future__ import annotations

import numpy as np

from carveprep.tools.confidence import clopper_pearson


def min_certifiable_repairs(alpha: float, delta: float) -> int:
    """Return the minimum repair count needed to certify ``alpha`` with zero observed errors."""
    assert 0.0 < alpha < 1.0 and 0.0 < delta < 1.0, f"alpha {alpha} and delta {delta} must be in (0,1)"
    return int(np.ceil(np.log(delta / 2.0) / np.log1p(-alpha)))


def _bound_at(candidate_correct: np.ndarray, candidate_score: np.ndarray, lam: float,
              delta: float) -> tuple[int, int, float]:
    """Repairs written at threshold ``lam``, wrong ones among them, and the upper risk bound."""
    written = candidate_score >= lam
    n = int(written.sum())
    k = int((~candidate_correct[written]).sum())
    return n, k, clopper_pearson(k, n, delta)[1]


def select_risk_gate(candidate_correct: np.ndarray, candidate_score: np.ndarray,
                     lambdas: np.ndarray, alpha: float, delta: float) -> float:
    """Return the last passing threshold and the calibration results for the tested grid."""
    correct = np.asarray(candidate_correct, dtype=bool).reshape(-1)
    score = np.asarray(candidate_score, dtype=float).reshape(-1)
    assert correct.shape == score.shape, f"correctness {correct.shape} vs score {score.shape}"
    grid = np.sort(np.asarray(lambdas, dtype=float).reshape(-1))[::-1]
    assert grid.size > 0, "select_risk_gate needs a non-empty lambda grid"
    floor = min_certifiable_repairs(alpha, delta)
    selected = float("inf")
    for lam in grid:
        n, _, upper = _bound_at(correct, score, float(lam), delta)
        if n < floor:
            continue                       # Skip thresholds with too few repairs to certify.
        if upper > alpha:
            break                          # Stop at the first failed test.
        selected = float(lam)
    return selected


def risk_gate_table(candidate_correct: np.ndarray, candidate_score: np.ndarray,
                    lambdas: np.ndarray, alpha: float, delta: float) -> list[dict]:
    """Per-lambda calibration ledger: repairs, wrong ones, empirical rate, bound and verdict."""
    correct = np.asarray(candidate_correct, dtype=bool).reshape(-1)
    score = np.asarray(candidate_score, dtype=float).reshape(-1)
    selected = select_risk_gate(correct, score, lambdas, alpha, delta)
    floor = min_certifiable_repairs(alpha, delta)
    ledger = []
    for lam in np.sort(np.asarray(lambdas, dtype=float).reshape(-1))[::-1]:
        n, k, upper = _bound_at(correct, score, float(lam), delta)
        ledger.append({"lambda": float(lam), "n_repairs": n, "k_wrong": k,
                       "mis_rewrite_rate": (k / n) if n else float("nan"),
                       "upper_bound": upper, "powerless": bool(n < floor),
                       "passes": bool(n >= floor and upper <= alpha),
                       "selected": bool(float(lam) == selected)})
    return ledger
