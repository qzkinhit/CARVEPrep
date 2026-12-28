"""Check witness tiers and validation thresholds across dependency groups."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import ErrorType, EvidenceTier, CARVEPrepConfig
from carveprep.core.evidence.validation_gate import apply_gate, gate_passed
from carveprep.core.evidence.witness import witness_tiers
from carveprep.core.signals.structural_evidence import group_majority_stats

FDS = [("key", "value")]

# Cover majority, tie, singleton and missing-value groups.
GROUPS: dict[str, list[str]] = {
    "m0": ["x", "x", "x", "x", "y"],
    "t0": ["p", "p", "q", "q"],
    "s0": ["z"],
    "n0": ["w", "w", "w", ""],
}


@pytest.fixture(scope="module")
def witness_frame() -> pd.DataFrame:
    """Flatten ``GROUPS`` into a two-column table plus a numeric payload column."""
    key = [k for k, values in GROUPS.items() for _ in values]
    value = [v for values in GROUPS.values() for v in values]
    return pd.DataFrame({"key": key, "value": value, "payload": np.arange(len(key), dtype=float)})


def _rows(frame: pd.DataFrame, key: str) -> np.ndarray:
    """Positions of the records belonging to one LHS group."""
    return np.flatnonzero(frame["key"].to_numpy() == key)


def test_group_majority_stats_counts_each_group_once(witness_frame: pd.DataFrame) -> None:
    stats = group_majority_stats(witness_frame, "key", "value", exclude_sentinels=True)
    assert stats["m0"] == (5.0, 4.0, 1.0, "x")
    assert stats["t0"][0] == 4.0 and stats["t0"][1] == 2.0 and stats["t0"][2] == 2.0
    assert stats["s0"] == (1.0, 1.0, 0.0, "z")
    # Exclude missing values from majority counts.
    assert stats["n0"] == (3.0, 3.0, 0.0, "w")


def test_strict_majority_yields_a_directed_witness(witness_frame: pd.DataFrame, cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = witness_tiers(witness_frame, FDS, cfg)
    j = list(witness_frame.columns).index("value")
    rows = _rows(witness_frame, "m0")
    minority = rows[witness_frame["value"].to_numpy()[rows] == "y"][0]
    assert EvidenceTier.DIRECTED_WITNESS <= tier[minority, j] < EvidenceTier.DIRECTED_WITNESS + 1
    assert bool(gate[minority, j]) is True
    assert str(candidate[minority, j]) == "x"
    assert int(error_type[minority, j]) == int(ErrorType.FD_VIOLATION)
    majority = rows[witness_frame["value"].to_numpy()[rows] == "x"]
    assert not gate[majority, j].any(), "a cell that agrees with its group is not a repair site"
    assert (tier[majority, j] == 0).all()


def test_tie_yields_an_undirected_witness(witness_frame: pd.DataFrame, cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, _ = witness_tiers(witness_frame, FDS, cfg)
    j = list(witness_frame.columns).index("value")
    rows = _rows(witness_frame, "t0")
    assert not gate[rows, j].any(), "a tie must not pass the validation gate"
    flagged = tier[rows, j]
    assert (flagged > 0).any(), "a tie is still a visible structural violation"
    assert flagged.max() < EvidenceTier.DIRECTED_WITNESS
    assert all(candidate[i, j] is None for i in rows if not gate[i, j])


def test_singleton_group_is_invisible(witness_frame: pd.DataFrame, cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = witness_tiers(witness_frame, FDS, cfg)
    j = list(witness_frame.columns).index("value")
    i = _rows(witness_frame, "s0")[0]
    assert tier[i, j] == 0.0
    assert bool(gate[i, j]) is False
    assert candidate[i, j] is None
    assert int(error_type[i, j]) == int(ErrorType.NONE)


def test_sentinel_in_a_majority_group_is_claimed_and_gated(witness_frame: pd.DataFrame,
                                                           cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = witness_tiers(witness_frame, FDS, cfg)
    j = list(witness_frame.columns).index("value")
    rows = _rows(witness_frame, "n0")
    i = rows[witness_frame["value"].to_numpy()[rows] == ""][0]
    assert tier[i, j] >= EvidenceTier.DIRECTED_WITNESS
    assert bool(gate[i, j]) is True
    assert str(candidate[i, j]) == "w"
    assert int(error_type[i, j]) in (int(ErrorType.FD_VIOLATION), int(ErrorType.MISSING))


def test_columns_outside_the_fd_carry_no_witness(witness_frame: pd.DataFrame, cfg: CARVEPrepConfig) -> None:
    tier, _, gate, _ = witness_tiers(witness_frame, FDS, cfg)
    j = list(witness_frame.columns).index("payload")
    assert (tier[:, j] == 0).all() and not gate[:, j].any()


def test_validation_gate_needs_both_support_and_margin(cfg: CARVEPrepConfig) -> None:
    assert gate_passed(0.9, 0.5, cfg) is True
    assert gate_passed(0.5, 0.5, cfg) is False, "support below min_fd_support"
    assert gate_passed(0.9, 0.05, cfg) is False, "margin below min_fd_margin"
    assert gate_passed(cfg.min_fd_support, cfg.min_fd_margin, cfg) is True, "the gate is inclusive"


def test_apply_gate_is_the_vectorised_gate(cfg: CARVEPrepConfig) -> None:
    support = np.array([[0.9, 0.5], [0.9, 0.61]])
    margin = np.array([[0.5, 0.5], [0.05, 0.20]])
    expected = np.array([[gate_passed(float(support[i, j]), float(margin[i, j]), cfg)
                          for j in range(2)] for i in range(2)], dtype=bool)
    assert np.array_equal(apply_gate(support, margin, cfg), expected)
