"""Return the table and weights from the BoostClean worker."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.BoostClean.boostclean import BOOSTING_ROUNDS, boostclean


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Detect and repair with the vendored BoostClean inside the isolated environment."""
    repaired, report = boostclean(dirty, blob_meta.label_column, blob_meta.name, BOOSTING_ROUNDS)
    return {"repaired": repaired, "sample_weight": None, "flagged": None,
            "note": "vendored official activedetect in an isolated environment", **report}
