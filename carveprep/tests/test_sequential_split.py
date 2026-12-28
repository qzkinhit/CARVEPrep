"""Check sequence order and error injection on sensor records."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from posttrain.tabpfn_lane.common import (SEQUENTIAL_BLOCKS, TEST_FRACTION, build_split, error_spec,
                                          hostable, inject_training, sequential_indices)
from carveprep.utils.contracts import DatasetBlob

N_RECORDS = 400
SENSORS = ("channel_a", "channel_b", "channel_c")


def make_sequence(n: int = N_RECORDS, seed: int = 0) -> DatasetBlob:
    """Create three numeric channels with a fault near the end of the sequence."""
    rng = np.random.default_rng(seed)
    label = (np.arange(n) >= n // 2).astype(int)
    frame = pd.DataFrame({c: rng.normal(loc=1.0 + 2.0 * label, scale=0.2, size=n) for c in SENSORS})
    frame["anomaly"] = label
    return DatasetBlob(name="synthetic_sequence", dirty=frame, clean=None, fds=[],
                       label_column="anomaly", task_type="classification",
                       feature_columns=list(SENSORS), domain={},
                       config={"is_timeseries": True, "has_clean": False})


@pytest.fixture(scope="module")
def sequence() -> DatasetBlob:
    """The synthetic sequence shared by this module."""
    return make_sequence()


def test_sequential_indices_partition_the_sequence():
    fit, test = sequential_indices(N_RECORDS, TEST_FRACTION, SEQUENTIAL_BLOCKS)
    assert sorted(np.concatenate([fit, test]).tolist()) == list(range(N_RECORDS))
    assert abs(len(test) / N_RECORDS - TEST_FRACTION) < 0.02


def test_sequential_indices_hold_out_the_tail_of_each_block():
    fit, test = sequential_indices(N_RECORDS, TEST_FRACTION, SEQUENTIAL_BLOCKS)
    assert np.all(np.diff(fit) > 0) and np.all(np.diff(test) > 0)
    block = N_RECORDS // SEQUENTIAL_BLOCKS
    for k in range(SEQUENTIAL_BLOCKS):
        lo, hi = k * block, (k + 1) * block
        in_block_test = test[(test >= lo) & (test < hi)]
        in_block_fit = fit[(fit >= lo) & (fit < hi)]
        assert in_block_fit.size and in_block_test.size
        assert in_block_fit.max() < in_block_test.min()


def test_split_needs_no_clean_counterpart(sequence: DatasetBlob):
    split = build_split(sequence, seed=0, reference_rows=40)
    total = len(split.train_df) + len(split.reference_df) + len(split.test_X)
    assert total == len(sequence.dirty)
    assert list(split.test_X.columns) == list(SENSORS)
    assert len(split.y_train) == len(split.train_df)


def test_split_is_chronological_and_carries_both_classes(sequence: DatasetBlob):
    split = build_split(sequence, seed=0, reference_rows=40)
    position = {v: i for i, v in enumerate(sequence.dirty[SENSORS[0]].to_numpy())}
    for part in (split.train_df[SENSORS[0]].to_numpy(), split.test_X[SENSORS[0]].to_numpy()):
        order = [position[v] for v in part]
        assert order == sorted(order)
    assert set(np.unique(split.test_y)) == {"0", "1"}
    assert set(np.unique(split.y_train)) == {"0", "1"}


def test_split_is_reproducible(sequence: DatasetBlob):
    first, second = build_split(sequence, 0, 40), build_split(sequence, 0, 40)
    assert first.train_df.equals(second.train_df)
    assert first.test_X.equals(second.test_X)


def test_mixture_drops_the_families_an_all_numeric_sequence_cannot_host(sequence: DatasetBlob):
    kept = hostable(error_spec("mixture", 0.4), sequence.dirty[list(SENSORS)], sequence.fds)
    assert set(kept) == {"missing", "label_noise"}


def test_injection_returns_a_mask_of_the_expected_size(sequence: DatasetBlob):
    split = build_split(sequence, seed=0, reference_rows=40)
    dirty, truth = inject_training(split, error_spec("mixture", 0.4), 0, sequence.fds, "anomaly")
    assert dirty.shape == split.train_df.shape
    assert truth.shape == split.train_df.shape
    assert truth.dtype == bool
    moved = split.train_df.astype(str).to_numpy() != dirty.astype(str).to_numpy()
    assert np.array_equal(truth, moved)
    assert 0.1 < truth.mean() < 0.6
