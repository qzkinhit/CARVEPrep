"""Compare structural evidence and model priors on injected violations and typos."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import CARVEPrepConfig
from carveprep.core.signals.conditional_entropy import conditional_entropy, entropy_gate
from carveprep.core.signals.prior_score import prior_score, record_prior
from carveprep.core.signals.structural_evidence import structural_evidence

from carveprep.tests.conftest import INJECTION_RATE, recall_at_budget

FD_UNDER_TEST = ("key", "b_code")
TYPO_COLUMN = "c_code"
LABEL = "label"
# Use the injection rate as the recall budget.
BUDGET = INJECTION_RATE
BLIND_SLACK = 0.20


@pytest.fixture(scope="module")
def dirty(corrupted_fd_table: tuple[pd.DataFrame, np.ndarray, np.ndarray]) -> pd.DataFrame:
    """The corrupted synthetic table."""
    return corrupted_fd_table[0]


@pytest.fixture(scope="module")
def cell_prior(dirty: pd.DataFrame, lgbm_cfg: CARVEPrepConfig) -> np.ndarray:
    """Cell-level column-conditional cross-fit prior of the corrupted table."""
    return prior_score(dirty, lgbm_cfg.prior_backend, lgbm_cfg.prior_k_folds,
                       lgbm_cfg.prior_max_rows, lgbm_cfg.seed, lgbm_cfg.device)


@pytest.fixture(scope="module")
def label_conditional_prior(dirty: pd.DataFrame, lgbm_cfg: CARVEPrepConfig) -> np.ndarray:
    """Record-level label-conditional prior."""
    features = [c for c in dirty.columns if c != LABEL]
    return record_prior(dirty[features], dirty[LABEL].to_numpy(), lgbm_cfg.prior_backend,
                        lgbm_cfg.prior_k_folds, lgbm_cfg.seed, lgbm_cfg.device)


def test_structural_evidence_hits_the_injected_cells(dirty: pd.DataFrame, corrupted_fd_table,
                                                     synthetic_fds: list[tuple[str, str]]) -> None:
    _, fd_mask, _ = corrupted_fd_table
    evidence = structural_evidence(dirty, synthetic_fds)
    assert evidence.shape == dirty.shape
    assert float(evidence.min()) >= 0.0 and float(evidence.max()) <= 1.0
    assert recall_at_budget(evidence, fd_mask, 4 * BUDGET) > 0.8
    assert evidence[fd_mask].mean() > evidence[~fd_mask].mean()


def test_record_prior_is_blind_to_same_distribution_fd_violations(
        label_conditional_prior: np.ndarray, dirty: pd.DataFrame, corrupted_fd_table) -> None:
    _, fd_mask, _ = corrupted_fd_table
    prior = np.asarray(label_conditional_prior, dtype=float)
    assert prior.shape == (len(dirty),)
    assert float(prior.min()) >= 0.0 and float(prior.max()) <= 1.0
    violated_record = fd_mask.any(axis=1)
    recall = recall_at_budget(prior, violated_record, BUDGET)
    assert recall <= BUDGET + BLIND_SLACK, f"label-conditional recall {recall:.3f} is not near {BUDGET}"


def test_structural_evidence_beats_the_label_conditional_prior(
        label_conditional_prior: np.ndarray, dirty: pd.DataFrame, corrupted_fd_table) -> None:
    _, fd_mask, _ = corrupted_fd_table
    violated_record = fd_mask.any(axis=1)
    structural = structural_evidence(dirty, [FD_UNDER_TEST]).max(axis=1)
    structural_recall = recall_at_budget(structural, violated_record, BUDGET)
    prior_recall = recall_at_budget(label_conditional_prior, violated_record, BUDGET)
    assert structural_recall > 0.8, f"structural recall {structural_recall:.3f}"
    assert structural_recall > prior_recall


def test_cell_prior_catches_typos(cell_prior: np.ndarray, dirty: pd.DataFrame,
                                  corrupted_fd_table) -> None:
    _, _, typo_mask = corrupted_fd_table
    assert cell_prior.shape == dirty.shape
    assert float(cell_prior.min()) >= 0.0 and float(cell_prior.max()) <= 1.0
    j = list(dirty.columns).index(TYPO_COLUMN)
    recall = recall_at_budget(cell_prior[:, j], typo_mask[:, j], 2 * BUDGET)
    assert recall > 0.5, f"typo recall at budget {2 * BUDGET} was {recall:.3f}"


def test_prior_score_columns_restricts_the_fits(cell_prior: np.ndarray, dirty: pd.DataFrame,
                                                lgbm_cfg: CARVEPrepConfig) -> None:
    j = list(dirty.columns).index(TYPO_COLUMN)
    restricted = prior_score(dirty, lgbm_cfg.prior_backend, lgbm_cfg.prior_k_folds,
                             lgbm_cfg.prior_max_rows, lgbm_cfg.seed, lgbm_cfg.device, None,
                             columns=[j])
    assert restricted.shape == cell_prior.shape
    assert np.allclose(restricted[:, j], cell_prior[:, j])
    others = [k for k in range(dirty.shape[1]) if k != j]
    assert not restricted[:, others].any(), "a column outside the list was scored"


def test_prior_score_columns_none_is_the_full_matrix(cell_prior: np.ndarray, dirty: pd.DataFrame,
                                                     lgbm_cfg: CARVEPrepConfig) -> None:
    every = list(range(dirty.shape[1]))
    full = prior_score(dirty, lgbm_cfg.prior_backend, lgbm_cfg.prior_k_folds,
                       lgbm_cfg.prior_max_rows, lgbm_cfg.seed, lgbm_cfg.device, None, columns=every)
    assert np.allclose(full, cell_prior)


def test_cross_fit_prior_is_seed_reproducible(dirty: pd.DataFrame, lgbm_cfg: CARVEPrepConfig) -> None:
    a = prior_score(dirty, lgbm_cfg.prior_backend, lgbm_cfg.prior_k_folds,
                    lgbm_cfg.prior_max_rows, lgbm_cfg.seed, lgbm_cfg.device)
    b = prior_score(dirty, lgbm_cfg.prior_backend, lgbm_cfg.prior_k_folds,
                    lgbm_cfg.prior_max_rows, lgbm_cfg.seed, lgbm_cfg.device)
    assert np.allclose(a, b)


def test_conditional_entropy_is_zero_on_a_deterministic_fd(fd_table: pd.DataFrame,
                                                           synthetic_fds) -> None:
    entropies = conditional_entropy(fd_table, synthetic_fds)
    assert set(entropies) == set(synthetic_fds)
    assert entropies[FD_UNDER_TEST] == pytest.approx(0.0, abs=1e-9)


def test_conditional_entropy_rises_with_violations(fd_table: pd.DataFrame, dirty: pd.DataFrame,
                                                   synthetic_fds) -> None:
    clean_h = conditional_entropy(fd_table, synthetic_fds)[FD_UNDER_TEST]
    dirty_h = conditional_entropy(dirty, synthetic_fds)[FD_UNDER_TEST]
    assert dirty_h > clean_h


def test_entropy_gate_drops_a_non_dependency(fd_table: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    frame = fd_table.copy()
    frame["noise_code"] = rng.choice(list("uvwxyz"), size=len(frame))
    fds = [FD_UNDER_TEST, ("key", "noise_code")]
    kept = entropy_gate(frame, fds, 1.0)
    assert FD_UNDER_TEST in kept
    assert ("key", "noise_code") not in kept
    assert entropy_gate(frame, fds, 10.0) == fds
