"""Test the conversion of allocated actions into training and support sets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import Action, CARVEPrepConfig
from carveprep.inference.support_replay import support_replay_plan
from carveprep.training.action_executor import execute_support_actions, execute_training_actions
from carveprep.utils.contracts import AllocationResult, SupportSet, TrainingSet

from carveprep.tests.conftest import make_evidence

LABEL = "label"
FEATURES = ["key", "value", "reading"]
WEIGHTS = np.array([1.0, 0.4, 1.0, 0.0, 0.8])
ACTIONS = np.array([Action.RETAIN, Action.DOWNWEIGHT, Action.REPAIR, Action.DELETE, Action.DOWNWEIGHT],
                   dtype=np.int8)
KEPT = np.array([0, 1, 2, 4])
REPAIRED_VALUE = "x"


@pytest.fixture(scope="module")
def allocation() -> AllocationResult:
    """Construct one record per action with the repaired value already in place."""
    dirty = pd.DataFrame({"key": ["g0"] * 5, "value": ["x", "x", "y", "x", "x"],
                          "reading": [0.0, 1.0, 2.0, 3.0, 4.0],
                          LABEL: ["pos", "pos", "neg", "neg", "pos"]})
    repaired = dirty.copy()
    repaired.at[2, "value"] = REPAIRED_VALUE
    flagged = repaired.astype(str).to_numpy() != dirty.astype(str).to_numpy()
    tier = np.zeros(dirty.shape, dtype=float)
    tier[2, 1] = 2.0
    evidence = make_evidence(tier)
    return AllocationResult(action=ACTIONS, sample_weight=WEIGHTS, repaired=repaired,
                            record_score=np.linspace(1.0, 0.0, 5), evidence=evidence,
                            chosen_policy="carveprep@1.0", flagged=flagged)


def test_counts_report_one_record_per_action(allocation: AllocationResult) -> None:
    assert allocation.counts() == {"n_repair": 1, "n_delete": 1, "n_downweight": 2, "n_retain": 1}


def test_delete_removes_the_record_from_the_training_set(allocation: AllocationResult) -> None:
    train = execute_training_actions(allocation, LABEL, FEATURES)
    assert isinstance(train, TrainingSet)
    assert len(train.X) == 4
    assert np.array_equal(np.asarray(train.kept_index), KEPT)
    assert (np.asarray(train.sample_weight) > 0).all(), "a surviving record has positive weight"


def test_downweight_survives_as_a_sample_weight(allocation: AllocationResult) -> None:
    train = execute_training_actions(allocation, LABEL, FEATURES)
    assert np.allclose(np.asarray(train.sample_weight, dtype=float), WEIGHTS[KEPT])


def test_repair_is_the_value_the_model_sees(allocation: AllocationResult) -> None:
    train = execute_training_actions(allocation, LABEL, FEATURES)
    assert list(train.X.columns) == FEATURES
    assert LABEL not in train.X.columns
    repair_position = int(np.flatnonzero(KEPT == 2)[0])
    assert train.X["value"].iloc[repair_position] == REPAIRED_VALUE
    assert train.n_repaired_cells == 1


def test_labels_follow_the_kept_records(allocation: AllocationResult) -> None:
    train = execute_training_actions(allocation, LABEL, FEATURES)
    expected = allocation.repaired[LABEL].to_numpy()[KEPT]
    assert np.array_equal(np.asarray(train.y).astype(str), expected.astype(str))


def test_support_set_replays_by_weight(allocation: AllocationResult, cfg: CARVEPrepConfig) -> None:
    support = execute_support_actions(allocation, LABEL, FEATURES, cfg)
    assert isinstance(support, SupportSet)
    assert support.replay_counts is not None
    counts = np.asarray(support.replay_counts)
    assert counts.shape == (len(support.X),)
    assert np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all() and counts.sum() > 0
    assert np.array_equal(counts, support_replay_plan(np.asarray(support.sample_weight)))


def test_support_set_never_replays_a_deleted_record(allocation: AllocationResult,
                                                    cfg: CARVEPrepConfig) -> None:
    support = execute_support_actions(allocation, LABEL, FEATURES, cfg)
    assert 3 not in set(np.asarray(support.kept_index).tolist())
    assert set(np.asarray(support.kept_index).tolist()) <= set(KEPT.tolist())


def test_a_feature_column_outside_the_table_fails_loudly(allocation: AllocationResult) -> None:
    with pytest.raises((AssertionError, KeyError)):
        execute_training_actions(allocation, LABEL, FEATURES + ["not_a_column"])
