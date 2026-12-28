"""Compare tier-based ranking with scalar fusion on controlled evidence."""
from __future__ import annotations

import numpy as np
import pytest

from carveprep.config import EvidenceTier, CARVEPrepConfig, Router
from carveprep.core.ranking.lexicographic_rank import fused_rank, lexicographic_rank, record_rank

from carveprep.tests.conftest import make_evidence

N_RECORDS = 6
N_COLUMNS = 4


def _tier_and_prior() -> tuple[np.ndarray, np.ndarray]:
    """Give record zero a directed witness and the remaining records maximal priors."""
    tier = np.zeros((N_RECORDS, N_COLUMNS), dtype=float)
    tier[0, 0] = float(EvidenceTier.DIRECTED_WITNESS)
    prior = np.zeros((N_RECORDS, N_COLUMNS), dtype=float)
    prior[1:, :] = 1.0
    return tier, prior


def test_one_witness_outranks_every_prior_only_record(cfg: CARVEPrepConfig) -> None:
    tier, prior = _tier_and_prior()
    score = lexicographic_rank(make_evidence(tier, prior=prior), cfg)
    assert score.shape == (N_RECORDS,)
    assert float(score.min()) >= 0.0 and float(score.max()) <= 1.0
    assert score[0] == pytest.approx(1.0), "the witnessed record is the top of the order"
    assert (score[0] > score[1:]).all()


def test_undirected_witness_still_outranks_the_prior(cfg: CARVEPrepConfig) -> None:
    tier, prior = _tier_and_prior()
    tier[0, 0] = float(EvidenceTier.UNDIRECTED_WITNESS)
    score = lexicographic_rank(make_evidence(tier, prior=prior), cfg)
    assert (score[0] > score[1:]).all()


def test_a_contradicted_label_outranks_every_prior_only_record(cfg: CARVEPrepConfig) -> None:
    flat = np.zeros((N_RECORDS, N_COLUMNS), dtype=float)
    prior = np.ones((N_RECORDS, N_COLUMNS), dtype=float)
    contradicted = np.zeros(N_RECORDS, dtype=bool)
    contradicted[0] = True
    prior[0, :] = 0.0
    score = lexicographic_rank(make_evidence(flat, prior=prior, contradicted=contradicted), cfg)
    assert (score[0] > score[1:]).all(), "the rejected label sorts above a saturated prior"
    witnessed = np.zeros((N_RECORDS, N_COLUMNS), dtype=float)
    witnessed[1, 0] = float(EvidenceTier.DIRECTED_WITNESS)
    tied = lexicographic_rank(make_evidence(witnessed, prior=np.ones((N_RECORDS, N_COLUMNS)),
                                            contradicted=contradicted), cfg)
    assert tied[0] > tied[1], "a rejected label ranks ahead of a record with a directed witness"
    assert (tied[2:] < tied[1]).all()


def test_prior_only_breaks_ties_inside_a_tier(cfg: CARVEPrepConfig) -> None:
    tier = np.full((3, N_COLUMNS), float(EvidenceTier.UNDIRECTED_WITNESS))
    prior = np.zeros((3, N_COLUMNS))
    prior[0, :], prior[1, :], prior[2, :] = 0.1, 0.6, 0.9
    score = lexicographic_rank(make_evidence(tier, prior=prior), cfg)
    assert score[0] < score[1] < score[2]


def test_record_prior_is_the_a3_tie_break(cfg: CARVEPrepConfig) -> None:
    tier = np.full((3, N_COLUMNS), float(EvidenceTier.UNDIRECTED_WITNESS))
    evidence = make_evidence(tier, prior=np.ones((3, N_COLUMNS)))
    score = lexicographic_rank(evidence, cfg, record_prior=np.array([0.1, 0.5, 0.9]))
    assert score[0] < score[1] < score[2]
    with pytest.raises(AssertionError):
        lexicographic_rank(evidence, cfg, record_prior=np.array([0.1, 0.5]))


def test_fused_head_lets_the_prior_win(cfg: CARVEPrepConfig) -> None:
    tier, prior = _tier_and_prior()
    evidence = make_evidence(tier, prior=prior)
    fused = fused_rank(evidence, cfg)
    lex = lexicographic_rank(evidence, cfg)
    assert (fused[1:] > fused[0]).all(), "all later rows outrank the first"
    assert (lex[1:] < lex[0]).all()


def test_record_rank_dispatches_on_the_router(cfg: CARVEPrepConfig) -> None:
    tier, prior = _tier_and_prior()
    evidence = make_evidence(tier, prior=prior)
    typed = record_rank(evidence, cfg.with_updates(router=Router.TYPED), None)
    fused = record_rank(evidence, cfg.with_updates(router=Router.FUSED), None)
    assert np.allclose(typed, lexicographic_rank(evidence, cfg))
    assert np.allclose(fused, fused_rank(evidence, cfg))


def test_ranking_does_not_mutate_its_evidence(cfg: CARVEPrepConfig) -> None:
    tier, prior = _tier_and_prior()
    evidence = make_evidence(tier, prior=prior)
    before_tier, before_prior = evidence.tier.copy(), evidence.prior_score.copy()
    lexicographic_rank(evidence, cfg)
    fused_rank(evidence, cfg)
    assert np.array_equal(evidence.tier, before_tier)
    assert np.array_equal(evidence.prior_score, before_prior)
