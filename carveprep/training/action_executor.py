"""Convert record actions into a weighted training set or an in-context support set."""
from __future__ import annotations

import numpy as np

from carveprep.config import Action, CARVEPrepConfig
from carveprep.utils.contracts import AllocationResult, SupportSet, TrainingSet


def _kept_rows(allocation: AllocationResult) -> np.ndarray:
    """Return the indices of records with positive sample weights."""
    weight = np.asarray(allocation.sample_weight, dtype=float).reshape(-1)
    action = np.asarray(allocation.action).reshape(-1)
    assert weight.size == len(allocation.repaired), (
        f"weights {weight.size} != records {len(allocation.repaired)}")
    assert action.size == weight.size, f"actions {action.size} != weights {weight.size}"
    assert np.array_equal(action == int(Action.DELETE), weight == 0.0), (
        "delete and sample_weight == 0 must name the same records")
    kept = np.flatnonzero(weight > 0.0)
    assert kept.size > 0, "the allocation deleted every record"
    return kept


def _repaired_cells(allocation: AllocationResult, kept: np.ndarray) -> int:
    """Count repaired cells in the retained records."""
    if allocation.flagged is None:
        return 0
    return int(np.asarray(allocation.flagged, dtype=bool)[kept].sum())


def execute_training_actions(allocation: AllocationResult, label_column: str,
                             feature_columns: list[str]) -> TrainingSet:
    """Materialise the training-side consumer input: deleted records gone, weights attached."""
    table = allocation.repaired
    assert label_column in table.columns, f"label column {label_column!r} missing from the table"
    kept = _kept_rows(allocation)
    weight = np.asarray(allocation.sample_weight, dtype=float).reshape(-1)
    return TrainingSet(X=table.iloc[kept][list(feature_columns)].reset_index(drop=True),
                       y=table.iloc[kept][label_column].to_numpy(),
                       sample_weight=weight[kept],
                       kept_index=kept,
                       n_repaired_cells=_repaired_cells(allocation, kept))


def execute_support_actions(allocation: AllocationResult, label_column: str,
                            feature_columns: list[str], cfg: CARVEPrepConfig) -> SupportSet:
    """Materialise the inference-side consumer input: weights become replay multiplicity."""
    from carveprep.inference.support_replay import support_replay_plan

    table = allocation.repaired
    assert label_column in table.columns, f"label column {label_column!r} missing from the table"
    kept = _kept_rows(allocation)
    weight = np.asarray(allocation.sample_weight, dtype=float).reshape(-1)[kept]
    max_replay = int(cfg.extra.get("support_max_replay", 3))
    return SupportSet(X=table.iloc[kept][list(feature_columns)].reset_index(drop=True),
                      y=table.iloc[kept][label_column].to_numpy(),
                      sample_weight=weight,
                      kept_index=kept,
                      replay_counts=support_replay_plan(weight, max_replay=max_replay))
