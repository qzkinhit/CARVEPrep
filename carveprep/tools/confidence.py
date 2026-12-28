"""Compute binomial confidence bounds for the repair risk gate."""
from __future__ import annotations

from scipy.stats import beta


def clopper_pearson(k: int, n: int, delta: float) -> tuple[float, float]:
    """Return the two-sided Clopper-Pearson interval at error level ``delta``."""
    assert 0 <= k <= n, f"clopper_pearson needs 0 <= k <= n, got k={k}, n={n}"
    assert 0.0 < delta < 1.0, f"delta must lie in (0,1), got {delta}"
    if n == 0:
        return 0.0, 1.0
    lower = 0.0 if k == 0 else float(beta.ppf(delta / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - delta / 2.0, k + 1, n - k))
    return lower, upper


def mis_rewrite_upper_bound(k: int, n: int, delta: float) -> float:
    """Upper confidence end of the mis-rewrite rate: ``k`` wrong rewrites out of ``n`` repairs."""
    return clopper_pearson(k, n, delta)[1]
