"""Run ActiveClean with the supplied reference sample and record budget."""
from __future__ import annotations

import math

import pandas as pd

from benchmark.Methods.ActiveClean.activeclean import LABELING_BUDGET, active_clean


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Importance-sample records by gradient length and reweight them against a clean sample."""
    assert reference_frame is not None, "ActiveClean needs a labelled clean sample as its oracle"
    label = blob_meta.label_column
    feats = [f for f in blob_meta.feature_columns if f in dirty.columns and f != label]
    budget = (LABELING_BUDGET if budget_fraction is None
              else int(math.ceil(float(budget_fraction) * len(dirty))))
    repaired, sample_weight, oracle_seen = active_clean(
        dirty, reference_frame, fds, label, blob_meta.task_type, feats, seed,
        budget=budget, oracle_aligned=False)
    flagged = repaired.astype(str).to_numpy() != dirty.astype(str).to_numpy()
    return {"repaired": repaired, "sample_weight": sample_weight, "flagged": flagged,
            "n_oracle_records": int(oracle_seen.sum()), "labeling_budget": budget,
            "note": "budgeted importance sampling against a clean sample, no cell value written"}
