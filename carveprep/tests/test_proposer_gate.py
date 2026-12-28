"""Test calibration of the model repair threshold."""
from __future__ import annotations

import numpy as np

from carveprep.config import CARVEPrepConfig, PriorBackend
from carveprep.core.risk import proposer_gate
from carveprep.core.risk.proposer_gate import CONFIDENCE_GRID, calibrate_proposer
from carveprep.tests.conftest import make_fd_table

REFERENCE = make_fd_table(n_groups=40, per_group=8, seed=5).drop(columns=["label"])
CFG = CARVEPrepConfig(device="cpu", prior_backend=PriorBackend.LIGHTGBM, seed=0)


def _oracle_predictions(truth: np.ndarray, confidence: float, wrong_share: float = 0.0):
    """A stand-in for ``cell_predictions`` that returns the clean value, a share of them deliberately wrong."""
    def predictions(df, backend, k_folds, max_rows, seed, fm_scorer, columns):
        predicted = np.full(df.shape, "", dtype=object)
        conf = np.zeros(df.shape, dtype=float)
        rng = np.random.default_rng(seed)
        for j in columns:
            predicted[:, j] = truth[:, j]
            conf[:, j] = confidence
            wrong = rng.random(len(df)) < wrong_share
            predicted[wrong, j] = "__wrong__"
        return predicted, conf
    return predictions


def test_the_gate_certifies_the_threshold_of_a_precise_proposer(monkeypatch):
    truth = REFERENCE.astype(str).to_numpy()
    monkeypatch.setattr(proposer_gate, "cell_predictions", _oracle_predictions(truth, 0.93))
    cal = calibrate_proposer(REFERENCE, [("key", "b_code")], CFG)
    assert cal.n_proposals > 0 and cal.n_written == cal.n_proposals and cal.n_wrong_written == 0
    assert np.isfinite(cal.threshold) and cal.threshold <= 0.93
    assert cal.threshold in set(CONFIDENCE_GRID.tolist())


def test_the_gate_closes_when_the_proposals_are_wrong_too_often(monkeypatch):
    truth = REFERENCE.astype(str).to_numpy()
    monkeypatch.setattr(proposer_gate, "cell_predictions", _oracle_predictions(truth, 0.93, wrong_share=0.5))
    cal = calibrate_proposer(REFERENCE, [("key", "b_code")], CFG)
    assert cal.n_proposals > 0
    assert not np.isfinite(cal.threshold) and cal.n_written == 0


def test_the_real_column_model_on_the_synthetic_table_does_not_certify():
    cal = calibrate_proposer(REFERENCE, [("key", "b_code")], CFG)
    assert cal.n_proposals > 0 and not np.isfinite(cal.threshold)
