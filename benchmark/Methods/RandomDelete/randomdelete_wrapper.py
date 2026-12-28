"""Apply uniform random deletion at the requested budget."""
from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark.Methods.RandomDelete.randomdelete import random_delete

DEFAULT_FRACTION = 0.6


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Delete a uniformly random ``budget_fraction`` of the records."""
    fraction = DEFAULT_FRACTION if budget_fraction is None else float(budget_fraction)
    sample_weight = random_delete(dirty, fraction, seed)
    return {"repaired": dirty.copy(), "sample_weight": sample_weight,
            "flagged": np.zeros(dirty.shape, dtype=bool),
            "note": f"uniformly random deletion of {fraction:.2f} of the records"}
