"""Sample records without replacement and assign them zero weight."""
from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "RandomDelete"


def random_delete(dirty: pd.DataFrame, fraction: float, seed: int = 0) -> np.ndarray:
    """Sample weights zeroing ``ceil(fraction * n)`` records drawn without replacement."""
    assert 0.0 <= fraction <= 1.0, f"delete fraction must lie in [0,1], got {fraction}"
    n = len(dirty)
    n_delete = int(np.ceil(fraction * n))
    sample_weight = np.ones(n, dtype=float)
    if n_delete:
        chosen = np.random.default_rng(seed).choice(n, size=min(n_delete, n), replace=False)
        sample_weight[chosen] = 0.0
    return sample_weight
