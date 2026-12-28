"""Test dependency mining on the reference frame."""
from __future__ import annotations

import numpy as np

from carveprep.api.carveprep import CARVEPrep
from carveprep.config import CARVEPrepConfig, PriorBackend
from carveprep.core.evidence.dependency_mining import mine_dependencies
from carveprep.tests.conftest import corrupt_fd_table, make_fd_table
from carveprep.utils.contracts import DatasetBlob


def test_the_released_dependency_is_mined_and_the_independent_column_is_not():
    reference = make_fd_table(n_groups=40, per_group=8, seed=5).drop(columns=["label"])
    cfg = CARVEPrepConfig(device="cpu", seed=0)
    mined = mine_dependencies(reference, [], cfg)
    assert ("key", "b_code") in mined, mined
    # Generate each column from the group key.
    assert {a for a, _ in mined} == {"key"}, mined
    assert mine_dependencies(reference, [("key", "b_code")], cfg) == [d for d in mined if d != ("key", "b_code")]


def test_mined_dependencies_produce_witnesses_on_the_dirty_table():
    clean = make_fd_table(n_groups=24, per_group=8, seed=0)
    dirty, mask, _typo = corrupt_fd_table(clean, rate=0.15, seed=1)
    reference = make_fd_table(n_groups=40, per_group=8, seed=3)
    blob = DatasetBlob(name="fake", dirty=dirty, clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=["key", "b_code", "c_code", "reading"])
    cfg = CARVEPrepConfig(device="cpu", seed=0, prior_backend=PriorBackend.LIGHTGBM)
    without = CARVEPrep(cfg=cfg, adapter=None).collect(blob, reference)
    with_mining = CARVEPrep(cfg=cfg.with_updates(mine_dependencies=True), adapter=None).collect(blob, reference)
    j = list(dirty.columns).index("b_code")
    assert ("key", "b_code") in with_mining.dependencies
    assert without.dependencies == []
    assert np.asarray(with_mining.tier)[:, j].max() >= 2.0 > np.asarray(without.tier)[:, j].max()
    corrupted = np.flatnonzero(mask[:, j])
    assert np.asarray(with_mining.gate_passed, dtype=bool)[corrupted, j].mean() > 0.5
