"""Replace cells with their validated candidate values."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.core.adoption.candidate_policies import repairall_policy
from carveprep.core.evidence import collect_evidence

NAME = "RepairAll"


def repairall(dirty: pd.DataFrame, fds: list[tuple[str, str]],
              cfg: CARVEPrepConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """Overwrite every gate-verified candidate cell, ignoring the record budget."""
    evidence = collect_evidence(dirty, fds, cfg, np.zeros(dirty.shape, dtype=float))
    repaired, _ = repairall_policy(dirty, evidence)
    flagged = repaired.astype(str).to_numpy() != dirty.astype(str).to_numpy()
    return repaired, flagged
