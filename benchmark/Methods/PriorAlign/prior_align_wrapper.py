"""Apply the sequence of operators selected by PriorAlign."""
from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark.Methods.PriorAlign.prioralign import prior_align

OBJECTIVE = "prior"


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Sequence cleaning operators greedily under the prior-gap reward."""
    assert reference_frame is not None, "PriorAlign scores its reward on a reference frame"
    label = blob_meta.label_column
    feats = [f for f in blob_meta.feature_columns if f in dirty.columns and f != label]
    repaired, sample_weight, sequence = prior_align(dirty, reference_frame, label,
                                                    blob_meta.task_type, feats, OBJECTIVE)
    weight = np.ones(len(dirty)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    flagged = repaired.astype(str).to_numpy() != dirty.astype(str).to_numpy()
    return {"repaired": repaired, "sample_weight": weight, "flagged": flagged,
            "chosen_sequence": sequence,
            "note": "Greedily reduce mean column-wise Jensen–Shannon divergence to the reference, "
                    "one operator at a time. The budget limits sequence length, not record count."}
