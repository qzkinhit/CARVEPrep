"""Rank records by evidence tier mass and normalized model prior."""
from __future__ import annotations

import numpy as np

from carveprep.config import CARVEPrepConfig
from carveprep.utils.contracts import EvidenceMatrices
from carveprep.utils.normalize import normalize_to_01

# Weight of the suspect count in the scalar-fusion comparison.
FUSED_SUSPECT_WEIGHT = 0.5


def _prior_term(evidence: EvidenceMatrices, record_prior: np.ndarray | None) -> np.ndarray:
    """Record-level prior mass: the argument, else the evidence's record prior, else the suspect cell sum."""
    given = record_prior if record_prior is not None else evidence.record_prior
    if given is None:
        return (np.asarray(evidence.prior_score, dtype=float) * evidence.suspect).sum(axis=1)
    prior = np.asarray(given, dtype=float).reshape(-1)
    assert prior.size == evidence.tier.shape[0], "record_prior must have one entry per record"
    return prior


def _tier_mass(evidence: EvidenceMatrices) -> np.ndarray:
    """Place contradicted labels ahead of records ranked by feature evidence alone."""
    from carveprep.config import EvidenceTier
    tier = np.asarray(evidence.tier, dtype=float)
    mass = tier.sum(axis=1)
    if evidence.label_contradicted is None:
        return mass
    contradicted = np.asarray(evidence.label_contradicted, dtype=float).reshape(-1)
    assert contradicted.size == mass.size, "label_contradicted must have one entry per record"
    # Order contradicted labels by their record prior.
    ceiling = float(EvidenceTier.DIRECTED_WITNESS) * tier.shape[1] + 1.0
    strength = _prior_term(evidence, None)
    return np.where(contradicted > 0, 2.0 * ceiling + ceiling * strength, mass)


def lexicographic_rank(evidence: EvidenceMatrices, cfg: CARVEPrepConfig,
                       record_prior: np.ndarray | None = None) -> np.ndarray:
    """Normalize the sum of weighted tier mass and the normalized prior to [0, 1]."""
    return normalize_to_01(cfg.lex_tier_weight * _tier_mass(evidence)
                           + normalize_to_01(_prior_term(evidence, record_prior)))


def fused_rank(evidence: EvidenceMatrices, cfg: CARVEPrepConfig,
               record_prior: np.ndarray | None = None) -> np.ndarray:
    """Combine the record prior, structural evidence and weighted suspect count."""
    suspect = evidence.suspect
    structural_mass = (np.asarray(evidence.structural_evidence, dtype=float) * suspect).sum(axis=1)
    return normalize_to_01(_prior_term(evidence, record_prior) + structural_mass
                           + FUSED_SUSPECT_WEIGHT * suspect.sum(axis=1))


def record_rank(evidence: EvidenceMatrices, cfg: CARVEPrepConfig,
                record_prior: np.ndarray | None = None) -> np.ndarray:
    """Select the ranking function configured by ``cfg.router``."""
    from carveprep.config import Router
    head = lexicographic_rank if cfg.router is Router.TYPED else fused_rank
    return head(evidence, cfg, record_prior)
