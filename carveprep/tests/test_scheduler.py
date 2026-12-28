"""Test scheduling, discounting and retention of the table and model."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from carveprep.config import Action, CARVEPrepConfig
from carveprep.training.scheduler import (ARMS, _ArmStats, _keep, discount_arms, run_schedule, select_arm,
                                     ucb_scores)
from carveprep.utils.contracts import AllocationResult, DatasetBlob

XI = 0.6


def _stats(counts: dict[str, tuple[float, float]]) -> dict[str, _ArmStats]:
    """Arm statistics from (count, total) pairs."""
    return {arm: _ArmStats(count=c, total=t) for arm, (c, t) in counts.items()}


def test_an_untried_arm_is_tried_first():
    stats = _stats({"allocate": (3.0, 1.5), "posttrain": (0.0, 0.0)})
    rng = np.random.default_rng(0)
    assert select_arm(stats, XI, stalled=0, stall_patience=2, rng=rng) == "posttrain"
    assert ucb_scores(stats, XI)["posttrain"] == float("inf")


def test_the_higher_return_per_cost_wins_once_both_are_tried():
    stats = _stats({"allocate": (4.0, 4.0), "posttrain": (4.0, 1.0)})
    rng = np.random.default_rng(0)
    assert select_arm(stats, XI, stalled=0, stall_patience=2, rng=rng) == "allocate"


def test_exploration_lifts_the_less_tried_arm():
    stats = _stats({"allocate": (20.0, 20.0), "posttrain": (1.0, 0.9)})
    low = ucb_scores(stats, xi=1e-6)
    high = ucb_scores(stats, xi=5.0)
    assert low["allocate"] > low["posttrain"]
    assert high["posttrain"] > high["allocate"]


def test_the_exploration_term_is_the_garivier_moulines_bound():
    stats = _stats({"allocate": (4.0, 2.0), "posttrain": (1.0, 0.5)})
    horizon = 5.0
    scores = ucb_scores(stats, XI)
    assert scores["allocate"] == pytest.approx(0.5 + 2.0 * np.sqrt(XI * np.log(horizon) / 4.0))
    assert scores["posttrain"] == pytest.approx(0.5 + 2.0 * np.sqrt(XI * np.log(horizon) / 1.0))


def test_a_stall_forces_exploration():
    stats = _stats({"allocate": (10.0, 10.0), "posttrain": (10.0, 0.0)})
    draws = {select_arm(stats, XI, stalled=3, stall_patience=2,
                        rng=np.random.default_rng(seed)) for seed in range(20)}
    assert draws == set(ARMS), "a stalled schedule must be able to reach either arm"


def test_the_stall_randomisation_can_be_switched_off():
    stats = _stats({"allocate": (10.0, 10.0), "posttrain": (10.0, 0.0)})
    draws = {select_arm(stats, XI, stalled=9, stall_patience=2, rng=np.random.default_rng(seed),
                        stall_random=False) for seed in range(20)}
    assert draws == {"allocate"}


def test_every_slice_discounts_both_arms():
    stats = _stats({"allocate": (2.0, 1.0), "posttrain": (4.0, 2.0)})
    discount_arms(stats, "allocate", reward=3.0, discount=0.5)
    assert stats["allocate"].count == pytest.approx(0.5 * 2.0 + 1.0)
    assert stats["allocate"].total == pytest.approx(0.5 * 1.0 + 3.0)
    assert stats["posttrain"].count == pytest.approx(0.5 * 4.0), "the idle arm decays its count"
    assert stats["posttrain"].total == pytest.approx(0.5 * 2.0), "the idle arm records no return"


def test_the_discount_forgets_an_old_return():
    stale = _ArmStats()
    for _ in range(6):
        stale.update(1.0, discount=0.5)
    fresh = _ArmStats()
    fresh.update(0.9, discount=0.5)
    for _ in range(6):
        stale.update(0.0, discount=0.5)
    assert fresh.mean > stale.mean


# Use the table tag to set reference accuracy in a three-slice schedule.
ACCURACY = {"dirty": 0.5, "alloc1": 0.7, "alloc2": 0.3}


def _tagged(tag: str, n: int = 12) -> pd.DataFrame:
    """Build a tagged table with one feature and one label."""
    return pd.DataFrame({"tag": [tag] * n, "feature": np.arange(n) % 3,
                         "label": ["pos", "neg"] * (n // 2)})


class _FakeCARVEPrep:
    """Return the next tagged table at each allocation step."""

    calls = 0

    def __init__(self, cfg=None, adapter=None) -> None:
        self.cfg, self.adapter = cfg, adapter

    def collect(self, blob, reference_frame=None):
        """Omit evidence to isolate the scheduler from the prior."""
        return None

    init_states: list = []
    trained: list = []          # Initial states in training call order.
    references: list = []       # Reference pairs in training call order.

    def allocate(self, blob, reference_frame=None, evidence=None, consumer=None,
                 init_state=None) -> AllocationResult:
        """The k-th call returns the table tagged alloc{k} with every record retained."""
        _FakeCARVEPrep.calls += 1
        _FakeCARVEPrep.init_states.append(init_state)
        table = _tagged(f"alloc{_FakeCARVEPrep.calls}")
        return AllocationResult(action=np.full(len(table), int(Action.RETAIN), dtype=np.int8),
                                sample_weight=np.ones(len(table)), repaired=table,
                                record_score=np.zeros(len(table)), evidence=None,
                                chosen_policy=f"carveprep{_FakeCARVEPrep.calls}",
                                flagged=np.zeros(table.shape, dtype=bool))


def _fake_model(index: int):
    """Build a model result for the scheduler test."""
    module = SimpleNamespace(state_dict=lambda: {"epoch": index})
    return SimpleNamespace(model=SimpleNamespace(model_=module), eval_model_factory=lambda: None,
                           index=index)


@pytest.fixture()
def scheduled(monkeypatch) -> tuple[list, pd.DataFrame, np.ndarray, object]:
    """Run a three-slice schedule with the allocator, the trainer and the probe replaced."""
    _FakeCARVEPrep.calls = 0
    _FakeCARVEPrep.init_states, _FakeCARVEPrep.trained, _FakeCARVEPrep.references = [], [], []
    trained, references = _FakeCARVEPrep.trained, _FakeCARVEPrep.references

    def fake_rowscores(probe, table, weights, reference_df, label, feats=None,
                       min_survivor_fraction=0.2):
        return np.full(len(reference_df), ACCURACY[str(table["tag"].iloc[0])], dtype=float)

    def fake_finetune(train, cfg, reference=None, lora=False, seed=0, init_state=None,
                      keep_initial=False):
        trained.append(init_state)
        references.append(reference)
        return _fake_model(len(trained))

    def fake_finetuned_rowscores(outcome, support_X, support_y, query_X, query_y):
        return np.full(len(query_X), ACCURACY[str(support_X["tag"].iloc[0])], dtype=float)

    monkeypatch.setattr("carveprep.api.carveprep.CARVEPrep", _FakeCARVEPrep)
    monkeypatch.setattr("carveprep.core.adoption.icl_probe.icl_rowscores", fake_rowscores)
    monkeypatch.setattr("carveprep.training.finetune_loop.finetune_tabpfn", fake_finetune)
    monkeypatch.setattr("carveprep.training.finetune_loop.icl_rowscores", fake_finetuned_rowscores)
    monkeypatch.setattr("carveprep.training.action_executor.execute_training_actions",
                        lambda allocation, label, feats: SimpleNamespace(
                            X=pd.DataFrame({"feature": []}), y=None))
    dirty = _tagged("dirty")
    blob = DatasetBlob(name="fake", dirty=dirty, clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=["tag", "feature"])
    history, table, weight, model = run_schedule(
        blob, CARVEPrepConfig(device="cpu"), reference_frame=_tagged("dirty", 8), adapter=object(),
        slices=3, stall_random=False, seed=0)
    return history, table, weight, model


def test_the_first_two_slices_try_both_arms(scheduled) -> None:
    history = scheduled[0]
    assert [entry.arm for entry in history[:2]] == list(ARMS)


def test_an_improving_slice_is_kept(scheduled) -> None:
    history = scheduled[0]
    assert history[0].kept is True
    assert history[0].reference_accuracy == pytest.approx(ACCURACY["alloc1"])
    assert history[0].chosen_policy == "carveprep1"


def test_a_losing_slice_is_reverted(scheduled) -> None:
    history, table, weight, _ = scheduled
    assert history[2].arm == "allocate"
    assert history[2].kept is False
    assert history[2].reference_accuracy == pytest.approx(ACCURACY["alloc2"])
    assert str(table["tag"].iloc[0]) == "alloc1", "a losing slice must not survive in the final table"
    assert weight.shape == (len(table),)


def test_the_post_trained_model_is_carried_out_of_the_schedule(scheduled) -> None:
    history, _table, _weight, model = scheduled
    assert history[1].arm == "posttrain" and history[1].kept is True
    assert model is not None and model.index == 2
    assert _FakeCARVEPrep.trained[1] == {"epoch": 1}, "the post-train step continues the kept model"


def test_the_exploration_term_is_measured_in_units_of_the_observed_returns():
    from carveprep.training.scheduler import reward_scale
    stats = {"allocate": _ArmStats(count=3.0, total=3.0 * 5e-4),
             "posttrain": _ArmStats(count=3.0, total=3.0 * 1e-4)}
    gap = abs(stats["allocate"].mean - stats["posttrain"].mean)
    unscaled = ucb_scores(stats, XI, scale=1.0)
    bonus_unscaled = unscaled["allocate"] - stats["allocate"].mean
    assert bonus_unscaled / gap > 1000.0, "at unit scale the term dwarfs every difference between the arms"
    scale = reward_scale([5e-4, 1e-4, 4e-4, 2e-4])
    scaled = ucb_scores(stats, XI, scale=scale)
    bonus_scaled = scaled["allocate"] - stats["allocate"].mean
    assert bonus_scaled / gap < 10.0, "in units of the observed spread the term is comparable to the returns"


def test_a_degenerate_return_history_gives_the_greedy_rule():
    from carveprep.training.scheduler import reward_scale
    assert reward_scale([0.3]) == 0.0
    assert reward_scale([0.3, 0.3, 0.3]) == 0.0
    stats = {"allocate": _ArmStats(count=2.0, total=0.6), "posttrain": _ArmStats(count=5.0, total=0.5)}
    greedy = ucb_scores(stats, XI, scale=0.0)
    assert greedy["allocate"] > greedy["posttrain"]


def test_both_arms_end_with_a_post_training_step_early_stopped_on_the_reference(scheduled) -> None:
    history, *_ = scheduled
    assert len(_FakeCARVEPrep.trained) == len(history) == 3
    assert all(reference is not None for reference in _FakeCARVEPrep.references)
    assert all(list(reference[0].columns) == ["feature"] for reference in _FakeCARVEPrep.references)
    assert len(_FakeCARVEPrep.references) == 3


def test_the_allocate_probes_continue_the_current_model(scheduled) -> None:
    history, *_ = scheduled
    allocate_slices = [entry.index for entry in history if entry.arm == "allocate"]
    assert allocate_slices[0] == 0 and _FakeCARVEPrep.init_states[0] is None
    if len(allocate_slices) > 1:
        assert _FakeCARVEPrep.init_states[1] == {"epoch": allocate_slices[1]}


def test_the_last_slice_is_greedy() -> None:
    stats = _stats({"allocate": (1.0, 0.10), "posttrain": (4.0, 0.12)})
    explored = ucb_scores(stats, xi=0.6, scale=1.0, remaining=1.0)
    assert explored["allocate"] > explored["posttrain"]
    final = ucb_scores(stats, xi=0.6, scale=1.0, remaining=0.0)
    assert final["allocate"] == pytest.approx(0.10) and final["posttrain"] == pytest.approx(0.03)


def test_a_forced_arm_sequence_switches_the_selector_off(monkeypatch) -> None:
    _FakeCARVEPrep.calls = 0
    _FakeCARVEPrep.init_states = []

    def fake_rowscores(probe, table, weights, reference_df, label, feats=None,
                       min_survivor_fraction=0.2):
        return np.full(len(reference_df), ACCURACY[str(table["tag"].iloc[0])], dtype=float)

    monkeypatch.setattr("carveprep.api.carveprep.CARVEPrep", _FakeCARVEPrep)
    monkeypatch.setattr("carveprep.core.adoption.icl_probe.icl_rowscores", fake_rowscores)
    monkeypatch.setattr("carveprep.training.finetune_loop.finetune_tabpfn",
                        lambda train, cfg, reference=None, lora=False, seed=0, init_state=None,
                        keep_initial=False: _fake_model(seed))
    monkeypatch.setattr("carveprep.training.finetune_loop.icl_rowscores",
                        lambda outcome, support_X, support_y, query_X, query_y:
                        np.full(len(query_X), ACCURACY[str(support_X["tag"].iloc[0])], dtype=float))
    monkeypatch.setattr("carveprep.training.action_executor.execute_training_actions",
                        lambda allocation, label, feats: SimpleNamespace(
                            X=pd.DataFrame({"feature": []}), y=None))
    blob = DatasetBlob(name="fake", dirty=_tagged("dirty"), clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=["tag", "feature"])
    history, *_ = run_schedule(blob, CARVEPrepConfig(device="cpu"), reference_frame=_tagged("dirty", 8),
                               adapter=object(), slices=4, stall_random=False, seed=0,
                               forced_arms=("allocate", "posttrain", "posttrain", "posttrain"))
    assert [entry.arm for entry in history] == ["allocate", "posttrain", "posttrain", "posttrain"]
    assert _FakeCARVEPrep.calls == 1


def test_a_slice_within_noise_of_the_retained_pair_is_kept() -> None:
    retained = np.where(np.arange(40) < 20, 1.0, np.tile([1.0, 0.0], 20))
    rows = np.where(np.arange(40) < 20, np.tile([1.0, 0.0], 20), 1.0)
    cfg = CARVEPrepConfig(device="cpu")
    assert _keep(retained, rows, cfg) is True
    assert _keep(np.ones(40), np.zeros(40), cfg) is False, "a clear loss is reverted"
    assert _keep(None, rows, cfg) is True and _keep(rows, None, cfg) is False


def test_losses_return_to_the_records_they_came_from() -> None:
    from carveprep.training.scheduler import _raise_prior
    cfg = CARVEPrepConfig(device="cpu")
    evidence = SimpleNamespace(record_prior=np.zeros(5))
    training = SimpleNamespace(kept_index=np.array([1, 3, 4]))
    prior = _raise_prior(evidence, training, SimpleNamespace(row_loss=np.array([0.0, 1.0, 2.0])), cfg)
    assert prior[[0, 1, 2]].tolist() == [0.0, 0.0, 0.0] and prior[4] > prior[3] > 0
