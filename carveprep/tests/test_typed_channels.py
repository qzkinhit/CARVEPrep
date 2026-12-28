"""Check validation of format, spelling and dependency repairs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import ErrorType, EvidenceTier, CARVEPrepConfig
from carveprep.core.evidence.typed_channels import (collect_evidence, content_preserving, format_candidate,
                                               format_channel, typo_channel)
from carveprep.core.evidence.witness import mask_fd_on_suspect_lhs, witness_tiers

REJECTED = ["j380", "3791k", "0101"]     # Removing a letter also removes the displaced digit.
ACCEPTED = {"12.0": "12", "1,000": "1000"}


def _matrices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Empty (tier, candidate, gate, error_type) matrices shaped like the table."""
    n, d = frame.shape
    return (np.zeros((n, d), dtype=float), np.full((n, d), None, dtype=object),
            np.zeros((n, d), dtype=bool), np.zeros((n, d), dtype=np.int8))


@pytest.fixture(scope="module")
def numeral_frame() -> pd.DataFrame:
    """A column whose dominant template is a bare numeral, holding the five cells under test."""
    bare = [str(100 + i) for i in range(20)]
    return pd.DataFrame({"amount": bare + REJECTED + list(ACCEPTED)})


def test_only_content_preserving_rewrites_are_candidates() -> None:
    for cell in REJECTED:
        assert not content_preserving(cell, format_candidate(cell)), f"{cell} loses alphanumeric content"
    for cell, expected in ACCEPTED.items():
        assert format_candidate(cell) == expected
        assert content_preserving(cell, expected)


def test_format_channel_writes_the_accepted_rewrites(numeral_frame: pd.DataFrame,
                                                     cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = _matrices(numeral_frame)
    format_channel(numeral_frame, cfg, tier, candidate, gate, error_type)
    cells = numeral_frame["amount"].to_numpy()
    for cell, expected in ACCEPTED.items():
        r = int(np.flatnonzero(cells == cell)[0])
        assert bool(gate[r, 0]) is True
        assert str(candidate[r, 0]) == expected
        assert int(error_type[r, 0]) == int(ErrorType.FORMAT)
        assert tier[r, 0] >= float(EvidenceTier.DIRECTED_WITNESS)


def test_a_lossy_rewrite_becomes_a_suspect_without_a_candidate(numeral_frame: pd.DataFrame,
                                                               cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = _matrices(numeral_frame)
    format_channel(numeral_frame, cfg, tier, candidate, gate, error_type)
    cells = numeral_frame["amount"].to_numpy()
    for cell in ("j380", "3791k"):
        r = int(np.flatnonzero(cells == cell)[0])
        assert bool(gate[r, 0]) is False
        assert candidate[r, 0] is None
        assert int(error_type[r, 0]) == int(ErrorType.FORMAT)
        assert float(EvidenceTier.UNDIRECTED_WITNESS) <= tier[r, 0] < float(EvidenceTier.DIRECTED_WITNESS)


def test_a_leading_zero_numeral_is_left_untouched(numeral_frame: pd.DataFrame, cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = _matrices(numeral_frame)
    format_channel(numeral_frame, cfg, tier, candidate, gate, error_type)
    r = int(np.flatnonzero(numeral_frame["amount"].to_numpy() == "0101")[0])
    assert bool(gate[r, 0]) is False
    assert candidate[r, 0] is None
    assert tier[r, 0] == 0.0
    assert int(error_type[r, 0]) == int(ErrorType.NONE)
    clean = int(np.flatnonzero(numeral_frame["amount"].to_numpy() == "100")[0])
    assert candidate[clean, 0] is None, "a cell already in the column convention is not a repair site"


def _typo_result(frame: pd.DataFrame, cfg: CARVEPrepConfig, cell: str) -> tuple[object, bool, float, int]:
    """Run the typo channel and read the (candidate, gate, tier, error type) of the first ``cell`` row."""
    tier, candidate, gate, error_type = _matrices(frame)
    typo_channel(frame, cfg, tier, candidate, gate, error_type)
    r = int(np.flatnonzero(frame.iloc[:, 0].to_numpy() == cell)[0])
    return candidate[r, 0], bool(gate[r, 0]), float(tier[r, 0]), int(error_type[r, 0])


def test_a_rare_misspelling_in_a_low_cardinality_column_is_repaired(cfg: CARVEPrepConfig) -> None:
    frame = pd.DataFrame({"grade": ["alpha"] * 30 + ["beta"] * 27 + ["alphq"]})
    value, gated, tier, error_type = _typo_result(frame, cfg, "alphq")
    assert str(value) == "alpha"
    assert gated is True
    assert tier >= float(EvidenceTier.DIRECTED_WITNESS)
    assert error_type == int(ErrorType.TYPO)


def test_a_rare_value_in_a_high_cardinality_column_is_left_alone(cfg: CARVEPrepConfig) -> None:
    frame = pd.DataFrame({"name": ["alpha"] * 10 + [f"n{i:02d}" for i in range(40)] + ["alphq"]})
    value, gated, tier, _ = _typo_result(frame, cfg, "alphq")
    assert value is None and gated is False and tier == 0.0
    lifted = cfg.with_updates(typo_max_cardinality=1.0)
    assert str(_typo_result(frame, lifted, "alphq")[0]) == "alpha", "the cardinality gate is what abstained"


def test_two_comparably_rare_values_name_no_direction(cfg: CARVEPrepConfig) -> None:
    frame = pd.DataFrame({"grade": ["alpha"] * 4 + ["alphq"] * 2 + ["beta"] * 40 + ["gamma"] * 40})
    value, gated, tier, _ = _typo_result(frame, cfg, "alphq")
    assert value is None and gated is False and tier == 0.0
    lowered = cfg.with_updates(typo_count_ratio=1.5)
    assert str(_typo_result(frame, lowered, "alphq")[0]) == "alpha", "the count ratio is what abstained"


# Use the dependency from a to key to flag a determinant of key to value.
FDS = [("a", "key"), ("key", "value")]


@pytest.fixture(scope="module")
def chained_frame() -> pd.DataFrame:
    """Record 4 sits in the wrong ``key`` group, record 12 violates its FD with a clean determinant."""
    a = ["A0"] * 5 + ["A1"] * 4 + ["A2"] * 4
    key = ["g0"] * 4 + ["g1"] + ["g1"] * 4 + ["g2"] * 4
    value = ["x"] * 4 + ["x"] + ["y"] * 4 + ["z", "z", "z", "w"]
    return pd.DataFrame({"a": a, "key": key, "value": value})


def test_the_fd_candidate_of_a_suspect_determinant_is_withdrawn(chained_frame: pd.DataFrame,
                                                                cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = witness_tiers(chained_frame, FDS, cfg)
    j_key, j_value = 1, 2
    assert bool(gate[4, j_key]) is True and str(candidate[4, j_key]) == "g0"
    assert bool(gate[4, j_value]) is True and str(candidate[4, j_value]) == "y"

    withdrawn = mask_fd_on_suspect_lhs(chained_frame, FDS, tier, candidate, gate, error_type)
    assert bool(withdrawn[4, j_value]) is True
    assert bool(gate[4, j_value]) is False and candidate[4, j_value] is None
    assert float(EvidenceTier.UNDIRECTED_WITNESS) <= tier[4, j_value] < float(EvidenceTier.DIRECTED_WITNESS)
    assert int(error_type[4, j_value]) == int(ErrorType.FD_VIOLATION), "the violation stays visible"
    assert bool(gate[4, j_key]) is True, "the determinant cell keeps its own witness"


def test_a_violation_with_a_clean_determinant_keeps_its_candidate(chained_frame: pd.DataFrame,
                                                                  cfg: CARVEPrepConfig) -> None:
    tier, candidate, gate, error_type = witness_tiers(chained_frame, FDS, cfg)
    withdrawn = mask_fd_on_suspect_lhs(chained_frame, FDS, tier, candidate, gate, error_type)
    assert not withdrawn[12].any()
    assert bool(gate[12, 2]) is True and str(candidate[12, 2]) == "z"
    assert tier[12, 2] >= float(EvidenceTier.DIRECTED_WITNESS)


def test_collect_evidence_applies_the_mask(chained_frame: pd.DataFrame, cfg: CARVEPrepConfig) -> None:
    evidence = collect_evidence(chained_frame, FDS, cfg, np.zeros(chained_frame.shape))
    assert bool(evidence.gate_passed[4, 2]) is False and evidence.candidate[4, 2] is None
    assert bool(evidence.gate_passed[12, 2]) is True and str(evidence.candidate[12, 2]) == "z"
