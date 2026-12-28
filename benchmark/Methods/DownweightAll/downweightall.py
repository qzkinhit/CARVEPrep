"""Set each suspect record's weight to ``cfg.min_weight``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.core.evidence import collect_evidence

NAME = "DownweightAll"


def downweightall(dirty: pd.DataFrame, fds: list[tuple[str, str]],
                  cfg: CARVEPrepConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (sample_weight in {min_weight,1}, suspect cell mask) for the dirty pool."""
    prior = np.zeros(dirty.shape, dtype=float)
    suspect = np.asarray(collect_evidence(dirty, fds, cfg, prior).suspect, dtype=bool)
    sample_weight = np.where(suspect.any(axis=1), float(cfg.min_weight), 1.0)
    return sample_weight, suspect
