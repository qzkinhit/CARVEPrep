"""Convert a selected policy into record actions, weights and repaired values."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import Action, CARVEPrepConfig
from carveprep.core.allocation.record_allocator import allocate_records
from carveprep.utils.contracts import AllocationResult, EvidenceMatrices

CARVEPREP_PREFIX = "carveprep@"


def assemble_allocation(chosen: str, candidates: dict[str, tuple[pd.DataFrame, np.ndarray | None]],
                        dirty: pd.DataFrame, fds: list[tuple[str, str]], evidence: EvidenceMatrices,
                        record_score: np.ndarray, cfg: CARVEPrepConfig,
                        candidate_scores: dict[str, float | None]) -> AllocationResult:
    """Rebuild an adopted tabular record-wise allocation at its selected fraction using the evidence rule.

    Among eligible records in budget, delete those with a rejected label or at least two unresolved
    structural cells, repair those with a validated value and no unresolved structural cell, and
    downweight the rest.
    """
    assert chosen in candidates or chosen.startswith(CARVEPREP_PREFIX), f"unknown adopted policy {chosen!r}"
    if chosen.startswith(CARVEPREP_PREFIX):
        values = cfg.extra.get("action_values") if cfg.extra.get("assemble_with_values") else None
        result = allocate_records(dirty, evidence, record_score,
                                  float(chosen[len(CARVEPREP_PREFIX):]), cfg, fds, values)
        result.chosen_policy = chosen
        result.candidate_scores = candidate_scores
        return result
    table, weights = candidates[chosen]
    return AllocationResult(action=_actions_from(table, dirty, weights),
                            sample_weight=_weights_of(weights, len(dirty)), repaired=table,
                            record_score=np.asarray(record_score, dtype=float), evidence=evidence,
                            chosen_policy=chosen, candidate_scores=candidate_scores,
                            flagged=table.astype(str).to_numpy() != dirty.astype(str).to_numpy())


def _weights_of(weights: np.ndarray | None, n: int) -> np.ndarray:
    """Sample weights of a candidate that carries none: every record retained at weight 1."""
    return np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float).reshape(-1)


def _actions_from(table: pd.DataFrame, dirty: pd.DataFrame,
                  weights: np.ndarray | None) -> np.ndarray:
    """Infer the actions from the table and weights, giving deletion precedence."""
    w = _weights_of(weights, len(dirty))
    action = np.full(len(dirty), int(Action.RETAIN), dtype=np.int8)
    action[(table.astype(str).to_numpy() != dirty.astype(str).to_numpy()).any(axis=1)] = int(Action.REPAIR)
    action[(w > 0.0) & (w < 1.0)] = int(Action.DOWNWEIGHT)
    action[w <= 0.0] = int(Action.DELETE)
    return action
