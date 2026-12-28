"""Check the error injector's masks, rates and reproducibility."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.detectors.error_injector import ERROR_TYPES, RECORD_PRESERVING, inject, inject_mixture
from carveprep.utils.sentinels import is_sentinel

from carveprep.tests.conftest import make_fd_table

FD = ("key", "b_code")
LABEL = "label"
RATE = 0.2

EXPECTED_TYPES = {"typo", "unit_inconsistency", "fd_violation", "cross_column_dependency",
                  "near_duplicate", "heavy_outlier", "selection_bias", "missing", "label_noise"}


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    """The clean synthetic table every injection in this module starts from."""
    return make_fd_table()


def _changed(clean: pd.DataFrame, dirty: pd.DataFrame) -> np.ndarray:
    """Cell-level mask of the values that actually differ between the two frames."""
    return clean.astype(str).to_numpy() != dirty.astype(str).to_numpy()


def test_registry_lists_the_nine_error_types() -> None:
    assert set(ERROR_TYPES) == EXPECTED_TYPES
    assert set(RECORD_PRESERVING) <= set(ERROR_TYPES)
    assert {"near_duplicate", "selection_bias"} & set(RECORD_PRESERVING) == set()


@pytest.mark.parametrize("error_type", sorted(EXPECTED_TYPES & set(RECORD_PRESERVING)))
def test_record_preserving_injection_accounts_for_every_touched_cell(clean: pd.DataFrame,
                                                                     error_type: str) -> None:
    dirty, mask = inject(clean, error_type, RATE, seed=0, fd=FD, label_column=LABEL)
    assert dirty.shape == clean.shape and list(dirty.columns) == list(clean.columns)
    assert isinstance(mask, pd.DataFrame) and mask.shape == clean.shape
    marked = mask.to_numpy().astype(bool)
    changed = _changed(clean, dirty)
    assert marked.sum() > 0, f"{error_type} injected nothing at rate {RATE}"
    assert int((changed & ~marked).sum()) == 0, f"{error_type} changed cells it did not report"
    assert changed.sum() >= 0.8 * marked.sum(), f"{error_type} reported cells it did not change"


@pytest.mark.parametrize("error_type", sorted(EXPECTED_TYPES))
def test_injection_is_seed_reproducible(clean: pd.DataFrame, error_type: str) -> None:
    a, ma = inject(clean, error_type, RATE, seed=0, fd=FD, label_column=LABEL)
    b, mb = inject(clean, error_type, RATE, seed=0, fd=FD, label_column=LABEL)
    c, _ = inject(clean, error_type, RATE, seed=11, fd=FD, label_column=LABEL)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ma, mb)
    assert not a.equals(c) or len(a) != len(c), f"{error_type} ignores its seed"


@pytest.mark.parametrize("error_type", sorted(EXPECTED_TYPES & set(RECORD_PRESERVING)))
def test_a_larger_rate_injects_more(clean: pd.DataFrame, error_type: str) -> None:
    _, low = inject(clean, error_type, 0.05, seed=0, fd=FD, label_column=LABEL)
    _, high = inject(clean, error_type, 0.30, seed=0, fd=FD, label_column=LABEL)
    assert int(high.to_numpy().sum()) > int(low.to_numpy().sum())


def test_missing_writes_sentinels(clean: pd.DataFrame) -> None:
    dirty, mask = inject(clean, "missing", RATE, seed=0, fd=FD, label_column=LABEL)
    rows, cols = np.where(mask.to_numpy().astype(bool))
    assert len(rows) > 0
    assert all(is_sentinel(dirty.iat[int(i), int(j)]) for i, j in zip(rows, cols))


def test_label_noise_only_flips_the_label(clean: pd.DataFrame) -> None:
    dirty, mask = inject(clean, "label_noise", RATE, seed=0, fd=FD, label_column=LABEL)
    marked = mask.to_numpy().astype(bool)
    j = list(clean.columns).index(LABEL)
    assert marked[:, j].sum() == marked.sum() > 0
    flipped = dirty[LABEL][marked[:, j]]
    assert set(flipped) <= set(clean[LABEL].unique()), "a flip stays inside the class set"
    assert (flipped.to_numpy() != clean[LABEL].to_numpy()[marked[:, j]]).all()


def test_label_noise_needs_a_label_column(clean: pd.DataFrame) -> None:
    with pytest.raises((AssertionError, ValueError, TypeError)):
        inject(clean, "label_noise", RATE, seed=0)


def test_fd_violation_stays_inside_the_right_hand_side(clean: pd.DataFrame) -> None:
    dirty, mask = inject(clean, "fd_violation", RATE, seed=0, fd=FD, label_column=LABEL)
    marked = mask.to_numpy().astype(bool)
    j = list(clean.columns).index(FD[1])
    assert marked[:, j].sum() == marked.sum() > 0
    assert set(dirty[FD[1]].unique()) <= set(clean[FD[1]].unique()), "same-distribution violation"


@pytest.mark.parametrize("error_type", ["near_duplicate", "selection_bias"])
def test_record_count_changing_types_return_an_aligned_mask(clean: pd.DataFrame,
                                                            error_type: str) -> None:
    dirty, mask = inject(clean, error_type, RATE, seed=0, fd=FD, label_column=LABEL)
    assert mask.shape == dirty.shape
    assert list(mask.columns) == list(dirty.columns)
    assert len(dirty) != len(clean)


def test_mixture_applies_every_component(clean: pd.DataFrame) -> None:
    spec = {"missing": 0.1, "typo": 0.1, "label_noise": 0.1}
    dirty, mask = inject_mixture(clean, spec, seed=0, fds=[FD], label_column=LABEL)
    marked = mask.to_numpy().astype(bool)
    assert dirty.shape == clean.shape and mask.shape == clean.shape
    assert marked.any(axis=0).sum() >= 2, "a mixture must touch more than one column"
    assert int((_changed(clean, dirty) & ~marked).sum()) == 0
    single = inject(clean, "missing", 0.1, seed=0, fd=FD, label_column=LABEL)[1].to_numpy().sum()
    assert marked.sum() > single, "the mixture is more than any one of its parts"


def test_unknown_error_type_fails_loudly(clean: pd.DataFrame) -> None:
    with pytest.raises((AssertionError, KeyError, ValueError)):
        inject(clean, "not_an_error_type", RATE, seed=0)
