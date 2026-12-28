"""Calibrate the model's repair confidence threshold on the reference frame."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.core.evidence.typed_channels import collect_evidence
from carveprep.core.risk.ltt_risk_gate import select_risk_gate
from carveprep.core.signals.prior_score import cell_predictions
from carveprep.detectors.error_injector import hostable, inject_mixture

CONFIDENCE_GRID = np.round(np.arange(0.50, 1.0, 0.01), 2)


@dataclass(frozen=True)
class ProposerCalibration:
    """Selected threshold and counts of proposed, accepted and incorrect repairs."""
    threshold: float
    n_proposals: int
    n_written: int
    n_wrong_written: int


def proposer_ledger(reference_features: pd.DataFrame, fds: list[tuple[str, str]], cfg: CARVEPrepConfig,
                    fm_scorer=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure proposal correctness, confidence and column index on perturbed reference features."""
    assert len(reference_features) > 0, "the proposer is calibrated on a non-empty reference frame"
    spec = hostable({"typo": cfg.value_inject_rate, "missing": cfg.value_inject_rate,
                     "fd_violation": cfg.value_inject_rate}, reference_features, fds)
    dirty, _mask = inject_mixture(reference_features, spec, cfg.seed, fds, None)
    evidence = collect_evidence(dirty, fds, cfg, np.zeros(dirty.shape, dtype=float))
    unverified = np.asarray(evidence.suspect, dtype=bool) & ~np.asarray(evidence.gate_passed, dtype=bool)
    columns = [j for j in range(dirty.shape[1]) if unverified[:, j].any()]
    empty = (np.zeros(0, dtype=bool), np.zeros(0, dtype=float), np.zeros(0, dtype=int))
    if not columns:
        return empty
    predicted, confidence = cell_predictions(dirty, cfg.prior_backend, cfg.prior_k_folds, cfg.prior_max_rows,
                                             cfg.seed, fm_scorer, columns)
    rows, cols = np.where(unverified & (confidence > 0.0))
    if rows.size == 0:
        return empty
    truth = reference_features.astype(str).to_numpy()
    correct = np.array([str(predicted[r, c]) == truth[r, c] for r, c in zip(rows, cols)], dtype=bool)
    return correct, confidence[rows, cols], cols


def calibrate_proposer(reference_features: pd.DataFrame, fds: list[tuple[str, str]], cfg: CARVEPrepConfig,
                       fm_scorer=None) -> ProposerCalibration:
    """Choose the confidence threshold for proposed repairs on perturbed reference cells."""
    correct, score, _cols = proposer_ledger(reference_features, fds, cfg, fm_scorer)
    if correct.size == 0:
        return ProposerCalibration(threshold=float("inf"), n_proposals=0, n_written=0, n_wrong_written=0)
    threshold = select_risk_gate(correct, score, CONFIDENCE_GRID, cfg.ltt_alpha, cfg.ltt_delta)
    written = score >= threshold
    return ProposerCalibration(threshold=float(threshold), n_proposals=int(correct.size),
                               n_written=int(written.sum()), n_wrong_written=int((~correct[written]).sum()))
