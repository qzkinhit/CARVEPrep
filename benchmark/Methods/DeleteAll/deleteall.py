"""Assign zero weight to each record with a suspect cell."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.core.adoption.candidate_policies import deleteall_policy
from carveprep.core.evidence import collect_evidence

NAME = "DeleteAll"


def deleteall(dirty: pd.DataFrame, fds: list[tuple[str, str]],
              cfg: CARVEPrepConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (sample_weight in {0,1}, suspect cell mask) for the dirty pool."""
    evidence = collect_evidence(dirty, fds, cfg, np.zeros(dirty.shape, dtype=float))
    _, sample_weight = deleteall_policy(dirty, evidence)
    return np.asarray(sample_weight, dtype=float), np.asarray(evidence.suspect, dtype=bool)
