"""Define the data structures shared across preparation and training."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetBlob:
    """Input table, optional aligned clean table, task metadata and constraints."""
    name: str
    dirty: pd.DataFrame
    clean: pd.DataFrame | None
    fds: list[tuple[str, str]]
    label_column: str
    task_type: str                       # "classification" | "regression"
    feature_columns: list[str]
    domain: dict[str, str] = field(default_factory=dict)
    config: dict = field(default_factory=dict)   # dataset-level flags, e.g. {"is_timeseries": True}
    modality: str = "table"              # "table" or "text": selects the evidence channels and the probe

    @property
    def shape(self) -> tuple[int, int]:
        return self.dirty.shape

    @property
    def is_timeseries(self) -> bool:
        return bool(self.config.get("is_timeseries", False))


@dataclass
class EvidenceMatrices:
    """Per-cell evidence and repair proposals with optional record-level scores."""
    prior_score: np.ndarray
    structural_evidence: np.ndarray
    tier: np.ndarray
    error_type: np.ndarray
    candidate: np.ndarray
    gate_passed: np.ndarray
    record_prior: np.ndarray | None = None   # Record prior in [0,1], shape (n,), when computed.
    label_contradicted: np.ndarray | None = None   # Label rejection mask, shape (n,), when computed.
    model_candidate: np.ndarray | None = None      # (n, d) value the column-conditional model predicts for the cell
    model_confidence: np.ndarray | None = None     # Held-out probability for each proposed cell value.
    model_threshold: float | None = None           # Calibrated confidence threshold for proposed repairs.
    dependencies: list | None = None               # Supplied and mined dependencies used for the evidence matrices.
    influence_score: np.ndarray | None = None      # Normalized influence deficit per record.
    feedback_flag: np.ndarray | None = None        # Records at or above the merged-prior quantile.

    @property
    def suspect(self) -> np.ndarray:
        return (self.tier > 0) | (self.prior_score >= 0.5) | (self.structural_evidence >= 0.5)


@dataclass
class AllocationResult:
    """Selected record actions, sample weights, repaired values and policy metadata."""
    action: np.ndarray
    sample_weight: np.ndarray
    repaired: pd.DataFrame
    record_score: np.ndarray
    evidence: EvidenceMatrices | None
    chosen_policy: str = "carveprep"
    candidate_scores: dict = field(default_factory=dict)
    flagged: np.ndarray | None = None      # cells changed by repair (n,d) bool
    n_repair_downweighted: int = 0         # Repaired rows downweighted for residual suspicion.

    def counts(self) -> dict[str, int]:
        from carveprep.config import Action
        a = np.asarray(self.action)
        return {"n_repair": int((a == Action.REPAIR).sum()), "n_delete": int((a == Action.DELETE).sum()),
                "n_downweight": int((a == Action.DOWNWEIGHT).sum()), "n_retain": int((a == Action.RETAIN).sum())}


@dataclass
class TrainingSet:
    """Retained training features and labels with positive sample weights."""
    X: pd.DataFrame
    y: np.ndarray
    sample_weight: np.ndarray            # strictly positive, aligned with X rows
    kept_index: np.ndarray               # Row positions in the input table.
    n_repaired_cells: int = 0


@dataclass
class SupportSet:
    """Inference-side consumer input: the in-context support set with a replay plan."""
    X: pd.DataFrame
    y: np.ndarray
    sample_weight: np.ndarray
    kept_index: np.ndarray
    replay_counts: np.ndarray | None = None   # integer replay multiplicity per kept row


@dataclass
class SliceReport:
    """Slice metrics, record losses and the updated prior for one round."""
    slices: pd.DataFrame
    row_loss: np.ndarray
    updated_prior: np.ndarray
    round: int = 0
