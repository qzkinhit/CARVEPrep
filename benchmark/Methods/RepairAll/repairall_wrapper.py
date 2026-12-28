"""Return the repaired table and mask of validated cells."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.RepairAll.repairall import repairall
from carveprep.config import CARVEPrepConfig


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Apply all validated repairs and retain every record."""
    cfg = CARVEPrepConfig(seed=seed)
    repaired, flagged = repairall(dirty, fds, cfg)
    return {"repaired": repaired, "sample_weight": None, "flagged": flagged,
            "note": "every gated candidate written, no record budget"}
