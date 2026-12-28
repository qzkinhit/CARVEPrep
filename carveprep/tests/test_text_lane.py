"""Test instruction corruption, evidence channels, action allocation and evaluation."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from carveprep.config import Action, ErrorType, CARVEPrepConfig
from carveprep.core.allocation.record_allocator import allocate_records
from carveprep.core.evidence.text_channels import collect_text_evidence, near_duplicate_witness, record_text
from carveprep.core.ranking.lexicographic_rank import record_rank
from carveprep.detectors.text_injector import TEXT_COLUMNS, TEXT_ERROR_FAMILIES, inject_text
from posttrain.llm_lane.common import TEXT_FDS, inject_training, text_config
from posttrain.llm_lane.text_data import build_text_split, generated_pool

POOL_RECORDS = 260
TRAIN_RECORDS = 200
REFERENCE_RECORDS = 30
TEST_RECORDS = 30
RATE = 0.3
RESPONSE = "response"


@pytest.fixture(scope="module")
def split():
    """The generated instruction pool cut into training, reference and held-out records."""
    return build_text_split(generated_pool(POOL_RECORDS, seed=0), 0, TRAIN_RECORDS,
                            REFERENCE_RECORDS, TEST_RECORDS)


@pytest.fixture(scope="module")
def text_cfg() -> CARVEPrepConfig:
    """The instruction lane's configuration at the shared budget."""
    return text_config(0, "cpu", 0.3)


def flat_losses(n: int, value: float = 2.0) -> np.ndarray:
    """A constant loss vector, so a test isolates the channels from the record prior."""
    return np.full(int(n), float(value))


def evidence_of(records: pd.DataFrame, cfg: CARVEPrepConfig, losses: np.ndarray | None = None,
                reference: np.ndarray | None = None):
    """Text evidence for a frame under a loss vector that defaults to a constant."""
    return collect_text_evidence(records, cfg,
                                 flat_losses(len(records)) if losses is None else losses,
                                 flat_losses(REFERENCE_RECORDS) if reference is None else reference)


def fires(evidence, error_type: ErrorType) -> np.ndarray:
    """Records carrying at least one cell claimed by ``error_type``."""
    return (np.asarray(evidence.error_type) == int(error_type)).any(axis=1)


def test_injection_preserves_records_and_marks_its_families(split):
    dirty, families = inject_training(split.train_df, RATE, seed=1)
    assert list(dirty.columns) == list(TEXT_COLUMNS)
    assert len(dirty) == len(split.train_df)
    assert set(families) == set(TEXT_ERROR_FAMILIES)
    expected = int(RATE * len(dirty))
    for family, mask in families.items():
        assert mask.size == len(dirty)
        assert 0.9 * expected <= int(mask.sum()) <= expected, family
    for family in ("response_mismatch", "format_noise", "truncation"):
        single, mask = inject_text(split.train_df, family, RATE, seed=2)
        assert (single[~mask][RESPONSE].to_numpy()
                == split.train_df[~mask][RESPONSE].to_numpy()).all(), family
        assert (single["instruction"].to_numpy() == split.train_df["instruction"].to_numpy()).all()


def test_each_channel_fires_on_its_own_family_only(split, text_cfg):
    channels = {"near_duplicate": ErrorType.DUPLICATE, "format_noise": ErrorType.FORMAT,
                "truncation": ErrorType.TRUNCATION}
    for family, error_type in channels.items():
        dirty, mask = inject_text(split.train_df, family, RATE, seed=3)
        evidence = evidence_of(dirty, text_cfg)
        detected = fires(evidence, error_type)
        assert detected[mask].all(), f"{family} is not fully detected by its own channel"
        assert not detected[~mask].any(), f"{family} channel fires on a clean record"
        for other, other_type in channels.items():
            if other != family:
                assert not fires(evidence, other_type).any(), f"{family} leaks into the {other} channel"


def test_response_mismatch_is_invisible_to_every_channel(split, text_cfg):
    dirty, mask = inject_text(split.train_df, "response_mismatch", RATE, seed=4)
    evidence = evidence_of(dirty, text_cfg)
    assert not np.asarray(evidence.tier).any()
    losses = flat_losses(len(dirty))
    losses[mask] += 3.0
    rejected = evidence_of(dirty, text_cfg, losses).label_contradicted
    assert rejected[mask].all() and not rejected[~mask].any()


def test_format_candidate_restores_the_clean_response(split, text_cfg):
    dirty, mask = inject_text(split.train_df, "format_noise", RATE, seed=5)
    evidence = evidence_of(dirty, text_cfg)
    column = list(dirty.columns).index(RESPONSE)
    rows = np.flatnonzero(mask)
    assert evidence.gate_passed[rows, column].all()
    for row in rows:
        assert evidence.candidate[row, column] == split.train_df.iat[int(row), column]
    assert not evidence.gate_passed[~mask].any()


def test_duplicate_witness_names_the_earlier_copy(split):
    dirty, mask = inject_text(split.train_df, "near_duplicate", RATE, seed=6)
    witness = near_duplicate_witness(record_text(dirty))
    assert sorted(witness) == sorted(np.flatnonzero(mask).tolist())
    for suspect, (earlier, score) in witness.items():
        assert earlier < suspect and score >= 0.8


def test_allocation_deletes_a_rejected_response(split, text_cfg):
    records = split.train_df.copy()
    losses = flat_losses(len(records))
    losses[7] = 20.0
    evidence = evidence_of(records, text_cfg, losses)
    assert evidence.label_contradicted[7] and evidence.label_contradicted.sum() == 1
    result = allocate_records(records, evidence, record_rank(evidence, text_cfg), 0.3, text_cfg,
                              TEXT_FDS)
    assert result.action[7] == int(Action.DELETE)
    assert result.sample_weight[7] == 0.0


def test_allocation_deletes_near_duplicates_and_repairs_format_noise(split, text_cfg):
    duplicated, duplicate_mask = inject_text(split.train_df, "near_duplicate", 0.1, seed=7)
    evidence = evidence_of(duplicated, text_cfg)
    result = allocate_records(duplicated, evidence, record_rank(evidence, text_cfg), 0.3, text_cfg,
                              TEXT_FDS)
    assert (result.action[duplicate_mask] == int(Action.DELETE)).all()

    formatted, format_mask = inject_text(split.train_df, "format_noise", 0.1, seed=8)
    evidence = evidence_of(formatted, text_cfg)
    result = allocate_records(formatted, evidence, record_rank(evidence, text_cfg), 0.3, text_cfg,
                              TEXT_FDS)
    assert (result.action[format_mask] == int(Action.REPAIR)).all()
    column = list(formatted.columns).index(RESPONSE)
    repaired = result.repaired.iloc[np.flatnonzero(format_mask), column].to_numpy()
    assert (repaired == split.train_df.iloc[np.flatnonzero(format_mask), column].to_numpy()).all()


def test_driver_smoke_writes_one_row_per_strategy(tmp_path, monkeypatch):
    from posttrain.llm_lane.f8_text_equal_budget import DEFAULT_METHODS, main
    out = tmp_path / "f8_text_smoke.csv"
    monkeypatch.setattr(sys, "argv", ["f8", "--smoke", "--model", "tiny", "--corpus", "generated",
                                      "--device", "cpu", "--out", str(out)])
    assert main() == 0
    rows = pd.read_csv(out)
    assert sorted(rows["method"]) == sorted(DEFAULT_METHODS)
    assert (rows["status"] == "ok").all()
    assert rows["test_nll"].notna().all()
    assert rows["test_acc"].isna().all()
    assert rows.loc[rows["method"] == "carveprep", "chosen_policy"].iloc[0]
