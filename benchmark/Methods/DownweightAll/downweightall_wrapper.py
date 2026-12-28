"""Return DownweightAll weights and the suspect-cell mask."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.DownweightAll.downweightall import downweightall
from carveprep.config import CARVEPrepConfig


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Downweight every record with at least one suspect cell to ``cfg.min_weight``."""
    cfg = CARVEPrepConfig(seed=seed)
    sample_weight, suspect = downweightall(dirty, fds, cfg)
    return {"repaired": dirty.copy(), "sample_weight": sample_weight, "flagged": suspect,
            "note": f"suspect records weighted {cfg.min_weight}, no value written"}
