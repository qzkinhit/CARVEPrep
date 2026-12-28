"""Apply Picket-style masked reconstruction to the dirty table."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.Picket.picket import DETECTION_TAU, picket


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Score every cell by masked-reconstruction loss and repair the flagged ones."""
    repaired, flagged = picket(dirty, seed)
    return {"repaired": repaired, "sample_weight": None, "flagged": flagged,
            "detection_tau": DETECTION_TAU,
            "note": "self-supervised masked reconstruction, detect then repair"}
