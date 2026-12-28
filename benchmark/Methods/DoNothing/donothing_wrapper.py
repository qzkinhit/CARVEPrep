"""Pass the input table through unchanged."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.DoNothing.donothing import donothing


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Return the dirty table and an empty detection mask."""
    repaired, flagged = donothing(dirty)
    return {"repaired": repaired, "sample_weight": None, "flagged": flagged,
            "note": "no action taken"}
