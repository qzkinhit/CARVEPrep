"""Schedule preparation and training slices against a shared budget."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from carveprep.config import ConsumerEnd, CARVEPrepConfig
from carveprep.core.adoption.bootstrap_rule import bootstrap_adopt, paired_bootstrap_gain
from carveprep.utils.contracts import DatasetBlob
from carveprep.utils.logger import get_logger

_LOG = get_logger(__name__)
ARMS = ("allocate", "posttrain")


@dataclass
class SliceRecord:
    """Selected operation, cost, gain and retention decision for one slice."""
    index: int
    arm: str
    reference_accuracy: float
    reward: float
    cost_seconds: float
    kept: bool
    chosen_policy: str = ""
    counts: dict = field(default_factory=dict)
    retained_accuracy: float = 0.0      # Reference accuracy of the retained pair before this slice.
    test_accuracy: float | str = ""     # Diagnostic value supplied by the slice callback.


@dataclass
class _ArmStats:
    """Discounted count N_a and discounted return S_a of one arm."""
    count: float = 0.0
    total: float = 0.0

    @property
    def mean(self) -> float:
        return 0.0 if self.count <= 0 else self.total / self.count

    def update(self, reward: float, discount: float, played: bool = True) -> None:
        """Discount this arm, then add the slice's count and return when this arm is the one that ran."""
        played_now = float(bool(played))
        self.count = discount * self.count + played_now
        self.total = discount * self.total + reward * played_now


def discount_arms(stats: dict[str, _ArmStats], arm: str, reward: float, discount: float) -> None:
    """Discount both arms and record the selected arm's return."""
    assert arm in stats, f"unknown arm {arm!r}"
    for name, stat in stats.items():
        stat.update(reward, discount, played=(name == arm))


def reward_scale(history: list[float]) -> float:
    """Scale exploration by the spread of observed returns."""
    if len(history) < 2:
        return 0.0
    return float(max(history) - min(history))


def ucb_scores(stats: dict[str, _ArmStats], xi: float, scale: float = 1.0,
               remaining: float = 1.0) -> dict[str, float]:
    """Compute discounted upper confidence bounds over the remaining budget."""
    horizon = max(float(sum(stat.count for stat in stats.values())), 1.0)
    scores = {}
    for arm, stat in stats.items():
        if stat.count <= 0.0:
            scores[arm] = float("inf")
            continue
        bonus = 2.0 * scale * remaining * float(np.sqrt(xi * np.log(horizon) / stat.count))
        scores[arm] = stat.mean + bonus
    return scores


def select_arm(stats: dict[str, _ArmStats], xi: float, stalled: int, stall_patience: int,
               rng: np.random.Generator, stall_random: bool = True, scale: float = 1.0,
               remaining: float = 1.0) -> str:
    """An untried arm first, a random arm after a stall, otherwise the highest upper bound."""
    untried = [arm for arm, stat in stats.items() if stat.count <= 0.0]
    if untried:
        return untried[0]
    if stall_random and stalled >= stall_patience:
        return str(rng.choice(list(stats)))
    scores = ucb_scores(stats, xi, scale, remaining)
    return max(scores, key=scores.get)


@dataclass
class _ScheduleState:
    """The retained pair (D_t, M_t): table, weights, allocation, evidence prior, model, accuracy."""
    table: pd.DataFrame
    weight: np.ndarray
    prior: np.ndarray | None
    model: object | None
    accuracy: float
    allocation: object | None = None
    rows: np.ndarray | None = None      # per-record correctness on the reference frame, paired-test ready


def run_schedule(blob: DatasetBlob, cfg: CARVEPrepConfig, reference_frame: pd.DataFrame, adapter: object,
                 slices: int = 6, discount: float = 0.8, stall_patience: int = 2,
                 stall_random: bool = True, seed: int = 0, arms: tuple[str, ...] = ARMS,
                 forced_arms: tuple[str, ...] | None = None, on_slice=None
                 ) -> tuple[list[SliceRecord], pd.DataFrame, np.ndarray, object | None]:
    """Execute the schedule and return the slice history and retained table and model."""
    from carveprep.api.carveprep import CARVEPrep
    from carveprep.training.action_executor import execute_training_actions
    from carveprep.training.closed_loop import _blob_meta
    from carveprep.training.finetune_loop import finetune_tabpfn
    from carveprep.training.slice_diagnosis import diagnose

    assert slices >= 2, "a schedule needs at least one slice per arm"
    assert arms and set(arms) <= set(ARMS), f"unknown arms {arms!r}"
    assert forced_arms is None or (len(forced_arms) == slices and set(forced_arms) <= set(arms)), \
        f"forced_arms must name one of {arms} for each of the {slices} slices, got {forced_arms!r}"
    rng = np.random.default_rng(seed)
    stats = {arm: _ArmStats() for arm in arms}
    carveprep = CARVEPrep(cfg=cfg, adapter=adapter)
    evidence, stalled = None, 0
    state = _ScheduleState(table=blob.dirty, weight=np.ones(len(blob.dirty)), prior=None, model=None,
                           accuracy=0.0)
    state.rows = _reference_rows(blob, state.table, state.weight, reference_frame, cfg, adapter, None)
    state.accuracy = 0.0 if state.rows is None else float(state.rows.mean())
    history: list[SliceRecord] = []

    def train_step(allocation, table, weight, start_model, step_seed):
        """One post-training step on the table, continuing ``start_model``, early-stopped on the frame."""
        training = execute_training_actions(_allocation_of(allocation, table, weight, blob),
                                            blob.label_column, blob.feature_columns)
        reference = (reference_frame[list(training.X.columns)],
                     reference_frame[blob.label_column].to_numpy())
        return training, finetune_tabpfn(training, cfg, reference, False, step_seed,
                                         init_state=_weights_of(start_model), keep_initial=True)

    returns: list[float] = []
    for index in range(slices):
        remaining = (slices - 1 - index) / max(slices - 1, 1)
        if forced_arms is not None:
            arm = forced_arms[index]
        else:
            arm = select_arm(stats, cfg.ucb_xi, stalled, stall_patience, rng, stall_random,
                             reward_scale(returns), remaining)
        started = time.perf_counter()
        table, weight, allocation = state.table, state.weight, state.allocation
        policy, counts = "", {}
        if arm == "allocate":
            staged = _stage(blob, table)
            evidence = carveprep.collect(staged, reference_frame) if evidence is None else evidence
            allocation = carveprep.allocate(staged, reference_frame=reference_frame, evidence=evidence,
                                       consumer=ConsumerEnd.TRAIN_SET,
                                       init_state=_weights_of(state.model))
            table, weight = allocation.repaired, allocation.sample_weight
            policy, counts = allocation.chosen_policy, allocation.counts()
        training, model = train_step(allocation, table, weight, state.model, seed + index)
        if evidence is not None:
            report = diagnose(model, training, _blob_meta(_stage(blob, table), index), evidence, cfg)
            evidence.record_prior = _raise_prior(evidence, training, report, cfg)
        rows = _reference_rows(blob, table, weight, reference_frame, cfg, adapter, model)
        accuracy = 0.0 if rows is None else float(rows.mean())
        cost = max(time.perf_counter() - started, 1e-6)
        previous = state.accuracy
        reward = (accuracy - previous) / (cost if cfg.reward_per_cost else 1.0)
        returns.append(reward)
        kept = _keep(state.rows, rows, cfg)
        improved = accuracy > previous + cfg.switch_margin
        if kept:
            state = _ScheduleState(table=table, weight=weight, prior=_prior_of(evidence), model=model,
                                   accuracy=accuracy, allocation=allocation, rows=rows)
        elif evidence is not None:
            evidence.record_prior = state.prior
        stalled = 0 if improved else stalled + 1
        discount_arms(stats, arm, reward, discount)
        test_accuracy = on_slice(table, weight, model) if on_slice is not None else ""
        history.append(SliceRecord(index=index, arm=arm, reference_accuracy=round(accuracy, 4),
                                   reward=round(reward, 6), cost_seconds=round(cost, 2), kept=kept,
                                   chosen_policy=policy, counts=counts,
                                   retained_accuracy=round(previous, 4), test_accuracy=test_accuracy))
        _LOG.info("slice %d arm %s accuracy %.4f reward %.5f kept %s test %s", index, arm, accuracy,
                  reward, kept, test_accuracy)
    return history, state.table, state.weight, state.model


def _keep(retained_rows: np.ndarray | None, rows: np.ndarray | None, cfg: CARVEPrepConfig) -> bool:
    """Revert a slice when the retained pair wins the paired reference comparison."""
    if rows is None:
        return False
    if retained_rows is None or retained_rows.shape != rows.shape:
        return True
    loss, p_loss = paired_bootstrap_gain(retained_rows, rows, cfg.bootstrap_n, cfg.seed)
    return not bootstrap_adopt(loss, p_loss, cfg.switch_margin, 0.0, cfg.bootstrap_p_beat)


def _stage(blob: DatasetBlob, table: pd.DataFrame) -> DatasetBlob:
    """The blob with its dirty table replaced by the current staged table."""
    from dataclasses import replace
    return replace(blob, dirty=table)


def _prior_of(evidence) -> np.ndarray | None:
    """A copy of the evidence prior, which is what a reverted slice restores."""
    if evidence is None or evidence.record_prior is None:
        return None
    return np.asarray(evidence.record_prior, dtype=float).copy()


def _weights_of(model) -> dict | None:
    """The module state dict of the post-trained model the next post-train slice continues from."""
    return None if model is None else model.model.model_.state_dict()


def _allocation_of(allocation, table: pd.DataFrame, weight: np.ndarray, blob: DatasetBlob):
    """The allocation to execute, or a retain-everything allocation before the first allocate slice."""
    if allocation is not None:
        return allocation
    from carveprep.config import Action
    from carveprep.utils.contracts import AllocationResult
    return AllocationResult(action=np.full(len(table), int(Action.RETAIN), dtype=np.int8),
                            sample_weight=weight, repaired=table,
                            record_score=np.zeros(len(table)), evidence=None,
                            chosen_policy="nofix",
                            flagged=np.zeros(table.shape, dtype=bool))


def _reference_rows(blob: DatasetBlob, table: pd.DataFrame, weight: np.ndarray,
                    reference_frame: pd.DataFrame, cfg: CARVEPrepConfig, adapter: object,
                    model: object | None) -> np.ndarray | None:
    """Score each reference record under the current table and model."""
    from carveprep.core.adoption.icl_probe import _surviving, icl_rowscores
    if model is None:
        return icl_rowscores(adapter, table, weight, reference_frame, blob.label_column,
                             blob.feature_columns, cfg.min_survivor_fraction)
    from carveprep.training.finetune_loop import icl_rowscores as finetuned_rowscores
    survivors = _surviving(table, weight, blob.label_column, blob.feature_columns, cfg.min_survivor_fraction)
    if survivors is None:
        return None
    support_X, support_y, _weights = survivors
    return finetuned_rowscores(model, support_X, support_y, reference_frame[list(support_X.columns)],
                               reference_frame[blob.label_column].astype(str).to_numpy())


def _raise_prior(evidence, training, report, cfg: CARVEPrepConfig) -> np.ndarray:
    """Update record priorities using post-training losses at the retained row positions."""
    from carveprep.utils.normalize import normalize_to_01
    current = evidence.record_prior
    if current is None:
        return None
    loss = np.zeros(len(current))
    loss[np.asarray(training.kept_index, dtype=int).reshape(-1)] = np.asarray(report.row_loss, dtype=float)
    return np.maximum(current, cfg.feedback_prior_boost * normalize_to_01(loss))
