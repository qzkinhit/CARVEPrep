"""Apply the record budget to Cleanlab label filtering."""
from __future__ import annotations

import math

import pandas as pd

from benchmark.Methods.Cleanlab.cleanlab import confident_learning_weights

DEFAULT_BUDGET_FRACTION = 0.3      # Default fraction of records to prune.


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Prune the budget of records whose given label the confident-learning ranking puts last."""
    label = blob_meta.label_column
    feats = [f for f in blob_meta.feature_columns if f in dirty.columns and f != label]
    fraction = DEFAULT_BUDGET_FRACTION if budget_fraction is None else float(budget_fraction)
    budget = int(math.ceil(fraction * len(dirty)))
    sample_weight, flagged, report = confident_learning_weights(dirty, label, feats, budget)
    return {"repaired": dirty.copy(), "sample_weight": sample_weight, "flagged": flagged,
            "budget": budget, "budget_fraction": fraction,
            "note": "confident learning at the shared record budget, no cell value written",
            **report}
