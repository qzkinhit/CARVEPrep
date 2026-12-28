"""Test paired reference scores with a betting e-process."""
from __future__ import annotations

import numpy as np


def betting_evalue(diff: np.ndarray, eps: float = 0.02, seed: int = 0) -> float:
    """Return the peak betting statistic over the shuffled paired differences, including the initial 1."""
    d = np.asarray(diff, dtype=float).reshape(-1)
    assert d.size > 0, "betting_evalue needs at least one paired difference"
    assert 0.0 <= eps < 1.0, f"eps must lie in [0,1), got {eps}"
    rng = np.random.default_rng(seed)
    y = (d + eps)[rng.permutation(d.size)]
    lam_cap = 0.5 / (1.0 - eps)
    log_e = sup_log_e = 0.0
    mean_run, var_run, n_run = 0.0, 1e-4, 1e-4
    for yi in y:
        variance = var_run / n_run
        lam = min(max(mean_run / (variance + mean_run ** 2 + 1e-8), 0.0), lam_cap)
        log_e += float(np.log1p(lam * yi))
        sup_log_e = max(sup_log_e, log_e)
        n_run += 1.0
        delta_i = yi - mean_run
        mean_run += delta_i / n_run
        var_run += delta_i * (yi - mean_run)
    return float(np.exp(min(sup_log_e, 500.0)))


def certified_verdict(diff: np.ndarray, n_candidates: int, eps: float, delta: float,
                      margin: float, best_gain: float) -> tuple[bool, float]:
    """Return the adoption decision and the peak betting statistic."""
    assert n_candidates >= 1, f"n_candidates must be >= 1, got {n_candidates}"
    assert 0.0 < delta < 1.0, f"delta must lie in (0,1), got {delta}"
    gain = float(np.asarray(diff, dtype=float).mean())
    evalue = betting_evalue(diff, eps=eps)
    return bool(evalue >= n_candidates / delta and gain > max(margin, best_gain)), float(evalue)


def certified_adopt(diff: np.ndarray, n_candidates: int, eps: float, delta: float,
                    margin: float, best_gain: float) -> bool:
    """Check the peak betting statistic against the cutoff and require a gain over NoFix."""
    return certified_verdict(diff, n_candidates, eps, delta, margin, best_gain)[0]
