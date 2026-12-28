"""Copy the input table and create an empty detection mask."""
from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "DoNothing"


def donothing(dirty: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a copy of the dirty table and an all-false flagged mask."""
    return dirty.copy(), np.zeros(dirty.shape, dtype=bool)
