"""Check which table and model supply the final accuracy in the closed-loop output."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from carveprep.config import Action, CARVEPrepConfig
from carveprep.training.closed_loop import RoundRecord
from carveprep.training.scheduler import run_schedule
from carveprep.utils.contracts import AllocationResult, DatasetBlob
from posttrain.tabpfn_lane import f4_closed_loop as f4

FINAL = 0.83
ACCURACY = {"dirty": 0.5, "alloc1": 0.7}


class _Sink:
    """Collect the driver's output rows in memory."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def write(self, row: dict) -> None:
        """Record one row."""
        self.rows.append(dict(row))


def _table(tag: str, n: int = 12) -> pd.DataFrame:
    """A table with one categorical feature and a two-value label, tagged for the fake probe."""
    return pd.DataFrame({"tag": [tag] * n, "feature": np.arange(n) % 3,
                         "label": ["pos", "neg"] * (n // 2)})


def _blob(dirty: pd.DataFrame) -> DatasetBlob:
    """Supply the feature and label names used by scheduling and scoring."""
    return DatasetBlob(name="fake", dirty=dirty, clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=["tag", "feature"])


def _split(frame: pd.DataFrame) -> SimpleNamespace:
    """A reference frame and a clean test split in the shape ``common.build_split`` returns."""
    return SimpleNamespace(reference_df=frame, test_X=frame[["tag", "feature"]],
                           test_y=frame["label"].astype(str).to_numpy())


class _FakeCARVEPrep:
    """Allocator stand-in: the allocate slice returns the tagged table with every record retained."""

    calls = 0

    def __init__(self, cfg=None, adapter=None) -> None:
        self.cfg, self.adapter = cfg, adapter

    def collect(self, blob, reference_frame=None):
        """Omit evidence to isolate the schedule from prior updates."""
        return None

    def allocate(self, blob, reference_frame=None, evidence=None, consumer=None,
                 init_state=None) -> AllocationResult:
        """The k-th call returns the table tagged alloc{k}."""
        _FakeCARVEPrep.calls += 1
        table = _table(f"alloc{_FakeCARVEPrep.calls}")
        return AllocationResult(action=np.full(len(table), int(Action.RETAIN), dtype=np.int8),
                                sample_weight=np.ones(len(table)), repaired=table,
                                record_score=np.zeros(len(table)), evidence=None,
                                chosen_policy=f"carveprep{_FakeCARVEPrep.calls}",
                                flagged=np.zeros(table.shape, dtype=bool))


@pytest.fixture()
def scored(monkeypatch) -> tuple[list, float, list]:
    """Run the two-slice schedule, score its retained pair, and write the cell's rows."""
    _FakeCARVEPrep.calls = 0
    seen: dict = {}

    def fake_rowscores(probe, table, weights, reference_df, label, feats=None,
                       min_survivor_fraction=0.2):
        return np.full(len(reference_df), ACCURACY[str(table["tag"].iloc[0])], dtype=float)

    def fake_finetune(train, cfg, reference=None, lora=False, seed=0, init_state=None,
                      keep_initial=False):
        module = SimpleNamespace(state_dict=lambda: {})
        return SimpleNamespace(model=SimpleNamespace(model_=module), eval_model_factory=lambda: None)

    def fake_finetuned_rowscores(outcome, support_X, support_y, query_X, query_y):
        return np.full(len(query_X), ACCURACY[str(support_X["tag"].iloc[0])], dtype=float)

    def fake_evaluate(outcome, support_X, support_y, test_X, test_y) -> float:
        seen.update(outcome=outcome, n_support=len(support_X), n_test=len(test_X))
        return FINAL

    monkeypatch.setattr("carveprep.api.carveprep.CARVEPrep", _FakeCARVEPrep)
    monkeypatch.setattr("carveprep.core.adoption.icl_probe.icl_rowscores", fake_rowscores)
    monkeypatch.setattr("carveprep.training.finetune_loop.finetune_tabpfn", fake_finetune)
    monkeypatch.setattr("carveprep.training.finetune_loop.icl_rowscores", fake_finetuned_rowscores)
    monkeypatch.setattr("carveprep.training.action_executor.execute_training_actions",
                        lambda allocation, label, feats: SimpleNamespace(
                            X=pd.DataFrame({"feature": []}), y=None))
    monkeypatch.setattr("posttrain.tabpfn_lane.common.evaluate_finetuned", fake_evaluate)

    blob = _blob(_table("dirty"))
    history, table, weight, model = run_schedule(blob, CARVEPrepConfig(device="cpu"),
                                                 reference_frame=_table("dirty", 8), adapter=object(),
                                                 slices=2, stall_random=False, seed=0)
    final = f4.final_test_accuracy(table, weight, model, _split(_table("dirty", 8)), blob,
                                  CARVEPrepConfig(device="cpu"))
    sink = _Sink()
    base = {"dataset": "fake", "seed": 0, "error_type": "mixture", "rho": 0.2,
            "adoption_rule": "bootstrap", "status": "ok", "error": ""}
    f4.write_cell(sink, [f4._slice_as_round(entry) for entry in history], base, final, 12.5)
    return sink.rows, final, [seen]


def test_the_retained_model_is_the_one_scored(scored) -> None:
    _rows, final, seen = scored
    assert final == pytest.approx(FINAL)
    assert seen[0]["outcome"] is not None, "the scored model must be the one the schedule retained"
    assert seen[0]["n_support"] == 12 and seen[0]["n_test"] == 8


def test_the_final_accuracy_is_written_on_every_row(scored) -> None:
    rows, final, _seen = scored
    assert len(rows) == 2
    assert [row["final_test_acc"] for row in rows] == [final, final]


def test_the_last_round_reports_it_as_its_test_accuracy(scored) -> None:
    rows, final, _seen = scored
    assert rows[-1]["test_acc"] == pytest.approx(final)
    assert rows[0]["test_acc"] == "", "an intermediate round is still decided on the reference frame"


def test_every_existing_column_survives(scored) -> None:
    rows, _final, _seen = scored
    assert set(f4.FIELDS) - {"final_test_acc"} <= set(rows[0])
    assert rows[0]["chosen_policy"].split(":")[0] in ("allocate", "posttrain")
    assert rows[0]["wall_seconds"] not in ("", None)


def _record(index: int, adopted: bool, tag: str) -> RoundRecord:
    """A round record carrying the table and the weights its allocation produced."""
    table = _table(tag)
    return RoundRecord(round=index, chosen_policy=f"policy{index}", counts={"n_retain": len(table)},
                       ref_acc=0.5 + 0.1 * index, test_acc=float("nan"), wall_seconds=1.0,
                       adopted=adopted, table=table, sample_weight=np.ones(len(table)))


def test_the_fixed_loop_scores_the_last_adopted_round(monkeypatch) -> None:
    records = [_record(0, True, "alloc1"), _record(1, True, "alloc2"), _record(2, False, "alloc3")]
    assert f4.retained_round(records).round == 1

    calls: list[tuple[str, int]] = []

    def fake_finetune_accuracy(train_df, y, w, reference, test, cfg, lora=False, **kwargs) -> float:
        calls.append((str(train_df["tag"].iloc[0]), len(train_df)))
        return FINAL

    monkeypatch.setattr(f4, "finetune_accuracy", fake_finetune_accuracy)
    incumbent = f4.retained_round(records)
    blob = _blob(_table("dirty"))
    final = f4.final_test_accuracy(incumbent.table, incumbent.sample_weight, None,
                                  _split(_table("dirty", 8)), blob, CARVEPrepConfig(device="cpu"))

    assert final == pytest.approx(FINAL)
    assert calls == [("alloc2", 12)], "exactly one post-training run, over the incumbent's table"


def test_a_row_built_without_a_final_accuracy_keeps_the_column_empty() -> None:
    row = f4.round_row({"round": 0, "chosen_policy": "nofix", "ref_acc": 0.5}, {"dataset": "fake"})
    assert row["final_test_acc"] == ""
    assert row["test_acc"] == ""


def test_the_round_row_carries_the_incumbent_decision() -> None:
    from posttrain.tabpfn_lane.f4_closed_loop import round_row
    lost = {"round": 1, "chosen_policy": "carveprep@0.3", "adopted": False, "ref_acc": 0.5, "counts": {}}
    won = {"round": 2, "chosen_policy": "carveprep@0.3", "adopted": True, "ref_acc": 0.6, "counts": {}}
    slice_row = {"round": 3, "chosen_policy": "allocate:carveprep@0.3", "counts": {}}
    base = {"dataset": "d", "seed": 0}
    assert round_row(lost, base)["adopted"] == 0
    assert round_row(won, base)["adopted"] == 1
    assert round_row(slice_row, base)["adopted"] == 1
