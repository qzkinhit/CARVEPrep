"""Check the influence feature used by the action-value estimator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.api.carveprep import CARVEPrep
from carveprep.config import CARVEPrepConfig, PriorBackend
from carveprep.core.allocation.action_value import FEATURE_NAMES, influence_deficit, record_features
from carveprep.tests.conftest import make_evidence, make_fd_table
from carveprep.utils.contracts import DatasetBlob

N = 40
D = 4


def _state(state_influence: bool, score: np.ndarray | None):
    """Record state of a small staged table with the influence score attached or absent."""
    frame = make_fd_table(n_groups=10, per_group=4).head(N).reset_index(drop=True).iloc[:, :D]
    tier = np.zeros((N, D))
    tier[:10, 1] = 2.6
    evidence = make_evidence(tier)
    evidence.influence_score = score
    unresolved = np.zeros((N, D), dtype=bool)
    return record_features(frame, evidence, None, unresolved, state_influence)


def test_state_vector_has_seventeen_columns():
    assert len(FEATURE_NAMES) == 17
    assert FEATURE_NAMES[-1] == "influence_score"
    assert _state(False, None).shape == (N, 17)


def test_influence_column_is_zero_with_the_flag_off():
    score = np.linspace(0.1, 0.9, N)
    assert np.all(_state(False, score)[:, -1] == 0.0)
    assert np.all(_state(False, None)[:, -1] == 0.0)


def test_influence_column_is_the_stored_score_with_the_flag_on():
    score = np.linspace(0.1, 0.9, N)
    assert np.allclose(_state(True, score)[:, -1], score)
    assert np.all(_state(True, None)[:, -1] == 0.0)


def test_deficit_separates_flipped_labels_from_clean_ones():
    clean = make_fd_table(n_groups=20, per_group=6)
    features = ["key", "b_code", "c_code"]
    reference = clean.iloc[::2].reset_index(drop=True)
    pool = clean.iloc[1::2].reset_index(drop=True)
    labels = pool["label"].astype(str).to_numpy().copy()
    flipped = np.arange(0, 10)
    labels[flipped] = np.where(labels[flipped] == "pos", "neg", "pos")
    deficit = influence_deficit(pool[features], pd.Series(labels), reference[features],
                               reference["label"], seed=0)
    assert deficit.shape == (len(pool),)
    assert deficit.min() >= 0.0 and deficit.max() <= 1.0
    rest = np.setdiff1d(np.arange(len(pool)), flipped)
    assert deficit[flipped].mean() > deficit[rest].mean()


def test_collect_stores_the_influence_score_against_a_reference_frame():
    clean = make_fd_table(n_groups=20, per_group=4)
    reference = clean.iloc[::2].reset_index(drop=True)
    pool = clean.iloc[1::2].reset_index(drop=True)
    blob = DatasetBlob(name="fd_synthetic", dirty=pool, clean=pool, fds=[("key", "b_code")],
                       label_column="label", task_type="classification",
                       feature_columns=["key", "b_code", "c_code", "reading"])
    cfg = CARVEPrepConfig(prior_backend=PriorBackend.LOGREG, prior_k_folds=3)
    evidence = CARVEPrep(cfg).collect(blob, reference_frame=reference)
    assert evidence.influence_score is not None
    assert evidence.influence_score.shape == (len(pool),)
    assert evidence.influence_score.min() >= 0.0 and evidence.influence_score.max() <= 1.0
    assert CARVEPrep(cfg).collect(blob).influence_score is None
