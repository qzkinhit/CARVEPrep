"""Return DeleteAll weights and a mask of suspect cells."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.DeleteAll.deleteall import deleteall
from carveprep.config import CARVEPrepConfig


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Drop records with at least one suspect cell."""
    cfg = CARVEPrepConfig(seed=seed)
    sample_weight, suspect = deleteall(dirty, fds, cfg)
    return {"repaired": dirty.copy(), "sample_weight": sample_weight, "flagged": suspect,
            "note": "records with any suspect cell removed, no value written"}
