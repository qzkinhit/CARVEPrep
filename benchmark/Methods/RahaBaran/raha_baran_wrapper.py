"""Return the corrected table and cells flagged by Raha and Baran."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.RahaBaran.raha_baran import LABELING_BUDGET, raha_baran


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Detect with Raha and correct with Baran inside the isolated environment."""
    assert reference_frame is not None, "Raha and Baran label through the shared reference frame"
    repaired, flagged, report = raha_baran(dirty, reference_frame, blob_meta.name, fds,
                                           LABELING_BUDGET)
    return {"repaired": repaired, "sample_weight": None, "flagged": flagged,
            "note": "official raha package in an isolated environment", **report}
