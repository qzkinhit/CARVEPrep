"""Alternate table preparation and post-training using record losses as feedback."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from importlib.util import find_spec

import numpy as np
import pandas as pd

from carveprep.config import ConsumerEnd, CARVEPrepConfig
from carveprep.training.action_executor import execute_training_actions
from carveprep.training.finetune_loop import finetune_tabpfn, icl_rowscores
from carveprep.training.slice_diagnosis import diagnose
from carveprep.utils.contracts import AllocationResult, DatasetBlob, EvidenceMatrices, TrainingSet
from carveprep.utils.logger import get_logger
from carveprep.utils.normalize import normalize_to_01

_LOG = get_logger(__name__)


@dataclass
class RoundRecord:
    """Scores, action counts and retained data for one preparation and training round."""
    round: int
    chosen_policy: str
    counts: dict
    ref_acc: float
    test_acc: float
    wall_seconds: float
    updated_prior: np.ndarray | None = None      # Record prior for the next round.
    slice_loss: float = float("nan")
    adopted: bool = False
    ref_rowscores: np.ndarray | None = None
    slices: pd.DataFrame | None = field(default=None, repr=False)
    # Store table rows and weights in pool order for evaluating the retained round.
    table: pd.DataFrame | None = field(default=None, repr=False)
    sample_weight: np.ndarray | None = field(default=None, repr=False)
    prior_used: np.ndarray | None = field(default=None, repr=False)   # Record prior used for allocation.
    n_short_runs: int = 0                    # Number of post-training runs used for adoption.
    candidate_scores: dict = field(default_factory=dict, repr=False)


def _blob_meta(blob: DatasetBlob, round_index: int) -> dict:
    """Dataset-level context that the adoption and diagnosis layers expect."""
    return {"name": blob.name, "fds": blob.fds, "label_column": blob.label_column,
            "feature_columns": list(blob.feature_columns), "task_type": blob.task_type,
            "is_timeseries": blob.is_timeseries, "round": int(round_index)}


def _collect(carveprep, blob: DatasetBlob, reference_frame: pd.DataFrame | None,
             prior: np.ndarray | None) -> EvidenceMatrices:
    """Collect evidence under the current prior."""
    evidence = carveprep.collect(blob, reference_frame)
    if prior is not None:
        merged = np.asarray(prior, dtype=float).reshape(-1)
        evidence.record_prior = merged
        cfg = carveprep.cfg
        if cfg.feedback_eligibility:
            flag = merged >= np.quantile(merged, cfg.feedback_loss_quantile)
            evidence.feedback_flag = flag
            evidence.label_contradicted = (flag if evidence.label_contradicted is None
                                           else np.asarray(evidence.label_contradicted, dtype=bool) | flag)
    return evidence


def _allocate(carveprep, blob: DatasetBlob, evidence: EvidenceMatrices,
              reference_frame: pd.DataFrame | None, round_index: int) -> AllocationResult:
    """Rank, build the candidate spectrum and adopt one policy against the training-set consumer."""
    allocation = carveprep.allocate(blob, reference_frame=reference_frame, evidence=evidence,
                               consumer=ConsumerEnd.TRAIN_SET)
    _LOG.info("round %d adopted candidate policy %s", round_index, allocation.chosen_policy)
    return allocation


def _feedback_prior(evidence: EvidenceMatrices, train: TrainingSet, report,
                    cfg: CARVEPrepConfig) -> np.ndarray | None:
    """Merge normalized losses into the record prior at the retained row positions."""
    current = evidence.record_prior
    if current is None:
        return None
    kept = np.asarray(train.kept_index, dtype=int).reshape(-1)
    loss = np.zeros(len(current), dtype=float)
    loss[kept] = np.asarray(report.row_loss, dtype=float)
    prior = np.asarray(current, dtype=float).reshape(-1)
    fed = normalize_to_01(loss)
    if cfg.feedback_merge == "max":
        return np.maximum(prior, cfg.feedback_prior_boost * fed)
    assert cfg.feedback_merge == "convex", f"unknown feedback_merge {cfg.feedback_merge!r}"
    # Preserve the previous prior for rows absent from training.
    fed = fed.copy()
    absent = np.ones(len(prior), dtype=bool)
    absent[kept] = False
    fed[absent] = prior[absent]
    beta = float(cfg.feedback_prior_boost)
    return (1.0 - beta) * prior + beta * fed


def run_round(blob: DatasetBlob, cfg: CARVEPrepConfig, reference_frame: pd.DataFrame | None,
              adapter, round_index: int, prior: np.ndarray | None = None,
              test: tuple[pd.DataFrame, np.ndarray] | None = None,
              incumbent: "RoundRecord | None" = None) -> RoundRecord:
    """Run preparation, training and evaluation and compute the next record prior."""
    from carveprep.api.carveprep import CARVEPrep

    started = time.time()
    round_cfg = cfg
    if incumbent is not None and incumbent.table is not None:
        extra = dict(cfg.extra.get("extra_candidates") or {})
        extra["incumbent"] = (incumbent.table, np.asarray(incumbent.sample_weight, dtype=float))
        round_cfg = cfg.with_updates(extra={**cfg.extra, "extra_candidates": extra})
    carveprep = CARVEPrep(cfg=round_cfg, adapter=adapter)
    evidence = _collect(carveprep, blob, reference_frame, prior)
    prior_used = None if evidence.record_prior is None else np.asarray(evidence.record_prior, dtype=float).copy()
    allocation = _allocate(carveprep, blob, evidence, reference_frame, round_index)
    train = execute_training_actions(allocation, blob.label_column, list(blob.feature_columns))
    reference = None
    if reference_frame is not None:
        reference = (reference_frame[list(blob.feature_columns)],
                     reference_frame[blob.label_column].to_numpy())
    outcome = finetune_tabpfn(train, cfg, reference=reference,
                              lora=bool(cfg.extra.get("lora", False)), seed=cfg.seed + round_index)
    ref_rowscores = None if reference is None else icl_rowscores(
        outcome, train.X, train.y, reference[0], reference[1])
    ref_acc = float("nan") if ref_rowscores is None else float(ref_rowscores.mean())
    test_acc = float("nan")
    if test is not None:
        test_acc = float(icl_rowscores(outcome, train.X, train.y, test[0], test[1]).mean())
    report = diagnose(outcome, train, _blob_meta(blob, round_index), evidence, cfg)
    _LOG.info("round %d policy %s ref_acc %.4f test_acc %.4f mean row loss %.4f",
              round_index, allocation.chosen_policy, ref_acc, test_acc, float(report.row_loss.mean()))
    scores = dict(allocation.candidate_scores or {})
    n_short = int(scores.get("n_finetuned", 0) or 0) * max(1, int(cfg.probe_seeds))
    return RoundRecord(round=int(round_index), chosen_policy=allocation.chosen_policy,
                       counts=allocation.counts(), ref_acc=ref_acc, test_acc=test_acc,
                       wall_seconds=time.time() - started,
                       updated_prior=_feedback_prior(evidence, train, report, cfg),
                       slice_loss=float(report.row_loss.mean()), ref_rowscores=ref_rowscores,
                       slices=report.slices, table=allocation.repaired,
                       sample_weight=np.asarray(allocation.sample_weight, dtype=float).reshape(-1),
                       prior_used=prior_used, n_short_runs=n_short, candidate_scores=scores)


def _beats_incumbent(candidate: RoundRecord, incumbent: RoundRecord | None,
                     cfg: CARVEPrepConfig) -> bool:
    """Compare reference scores by paired bootstrap or the configured accuracy margin."""
    if incumbent is None:
        return True
    if (candidate.ref_rowscores is not None and incumbent.ref_rowscores is not None
            and find_spec("carveprep.core.adoption.bootstrap_rule") is not None):
        from carveprep.core.adoption.bootstrap_rule import paired_bootstrap_gain

        gain, p_beat = paired_bootstrap_gain(candidate.ref_rowscores, incumbent.ref_rowscores,
                                             cfg.bootstrap_n, cfg.seed)
        _LOG.info("round %d paired gain %.4f p_beat %.2f", candidate.round, gain, p_beat)
        return bool(gain > cfg.switch_margin and p_beat >= cfg.bootstrap_p_beat)
    return bool(candidate.ref_acc > incumbent.ref_acc + cfg.switch_margin)


def next_prior(record: RoundRecord, cfg: CARVEPrepConfig, round_index: int) -> np.ndarray | None:
    """Use the updated prior, restore the initial prior or permute the updated prior."""
    mode = cfg.feedback_mode
    assert mode in ("real", "frozen", "shuffled"), f"unknown feedback_mode {mode!r}"
    if mode == "frozen" or record.updated_prior is None:
        return None
    if mode == "shuffled":
        rng = np.random.default_rng(cfg.seed + 7919 * (round_index + 1))
        return np.asarray(record.updated_prior, dtype=float)[rng.permutation(len(record.updated_prior))]
    return record.updated_prior


def run_closed_loop(blob: DatasetBlob, cfg: CARVEPrepConfig, reference_frame: pd.DataFrame | None,
                    adapter, rounds: int, test: tuple[pd.DataFrame, np.ndarray] | None = None
                    ) -> list[RoundRecord]:
    """Run the configured rounds and track the retained table and feedback prior."""
    assert rounds >= 1, f"the closed loop needs at least one round, got {rounds}"
    records: list[RoundRecord] = []
    incumbent: RoundRecord | None = None
    prior: np.ndarray | None = None
    for round_index in range(rounds):
        record = run_round(blob, cfg, reference_frame, adapter, round_index, prior=prior, test=test,
                           incumbent=incumbent if cfg.feedback_union else None)
        if cfg.feedback_union:
            # The union comparison includes the incumbent as a candidate.
            record.adopted = incumbent is None or record.chosen_policy != "incumbent"
        else:
            record.adopted = _beats_incumbent(record, incumbent, cfg)
        if record.adopted:
            incumbent = record
        _LOG.info("round %d adopted=%s incumbent policy %s", round_index, record.adopted,
                  incumbent.chosen_policy if incumbent is not None else "none")
        prior = next_prior(record, cfg, round_index)
        records.append(record)
    return records
