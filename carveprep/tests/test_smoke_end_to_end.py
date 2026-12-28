"""Run evidence collection, allocation, execution and evaluation on Hospitals."""
from __future__ import annotations

import numpy as np
import pytest

from carveprep.api.carveprep import CARVEPrep
from carveprep.config import Action, ConsumerEnd, CARVEPrepConfig, PriorBackend
from carveprep.utils.metrics import detection_metrics, repair_quality

pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def hospitals():
    """Two hundred Hospitals records with their native errors."""
    from tools.dataset_io import load_dataset
    return load_dataset("hospitals", max_rows=200, seed=0)


@pytest.fixture(scope="module")
def allocation(hospitals):
    """One full pass of the pipeline with the light backend and a clean reference frame."""
    cfg = CARVEPrepConfig(action_rule="evidence", repair_free_budget=False, prior_backend=PriorBackend.LOGREG, device="cpu", adoption_probe="proxy")
    carveprep = CARVEPrep(cfg)
    evidence = carveprep.collect(hospitals)
    reference = hospitals.clean.sample(80, random_state=1)
    result = carveprep.allocate(hospitals, reference_frame=reference, evidence=evidence)
    return carveprep, evidence, result


def test_evidence_is_shaped_like_the_table_and_grades_some_cells(hospitals, allocation):
    _, evidence, _ = allocation
    shape = hospitals.dirty.shape
    for matrix in (evidence.prior_score, evidence.structural_evidence, evidence.tier,
                   evidence.error_type, evidence.candidate, evidence.gate_passed):
        assert matrix.shape == shape
    assert evidence.record_prior is not None and evidence.record_prior.shape == (shape[0],)
    assert int((evidence.tier > 0).sum()) > 0
    assert int(evidence.gate_passed.sum()) > 0


def test_allocation_is_internally_consistent(hospitals, allocation):
    _, _, result = allocation
    n = len(hospitals.dirty)
    assert result.action.shape == (n,) and result.sample_weight.shape == (n,)
    assert np.all((result.sample_weight >= 0.0) & (result.sample_weight <= 1.0))
    assert np.all(result.sample_weight[result.action == Action.DELETE] == 0.0)
    assert np.all(result.sample_weight[result.action == Action.RETAIN] == 1.0)
    written = result.flagged.any(axis=1)
    assert not written[result.action == Action.DELETE].any()
    assert not written[result.action == Action.RETAIN].any()
    assert sum(result.counts().values()) == n


def test_both_consumers_execute_the_same_allocation(hospitals, allocation):
    carveprep, _, result = allocation
    training = carveprep.execute(result, hospitals, ConsumerEnd.TRAIN_SET)
    support = carveprep.execute(result, hospitals, ConsumerEnd.SUPPORT_SET)
    kept = int((result.sample_weight > 0).sum())
    assert len(training.X) == kept and training.sample_weight.size == kept
    assert np.all(training.sample_weight > 0.0)
    assert len(support.X) == kept
    if support.replay_counts is not None:
        assert support.replay_counts.min() >= 1


def test_the_adopted_policy_is_one_that_was_built(allocation):
    _, _, result = allocation
    assert isinstance(result.chosen_policy, str) and result.chosen_policy
    assert "nofix" in result.candidate_scores
    assert result.chosen_policy in result.candidate_scores or "@" in result.chosen_policy


def test_metrics_run_on_the_result(hospitals, allocation):
    _, _, result = allocation
    truth = hospitals.clean.astype(str).to_numpy() != hospitals.dirty.astype(str).to_numpy()
    detection = detection_metrics(truth, result.flagged)
    repair = repair_quality(hospitals.clean, hospitals.dirty, result.repaired)
    assert 0.0 <= detection["f1"] <= 1.0
    assert 0.0 <= repair["mis_rewrite_rate"] <= 1.0
    assert repair["cells_changed"] == int(result.flagged.sum())
