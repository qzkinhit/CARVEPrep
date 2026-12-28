"""Split tabular data, inject errors and evaluate prepared tables."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from carveprep.api import CARVEPrep
from carveprep.config import ConsumerEnd, ErrorType, CARVEPrepConfig, PriorBackend
from carveprep.core.adoption.candidate_policies import deleteall_policy, external_sources, repairall_policy
from carveprep.core.evidence import collect_evidence
from carveprep.core.signals.prior_score import record_prior
from carveprep.detectors.error_injector import inject, inject_mixture, text_columns
from carveprep.inference.support_replay import expand_support, support_replay_plan
from carveprep.training.action_executor import execute_training_actions
from carveprep.training.finetune_loop import evaluate_finetuned, finetune_tabpfn, icl_rowscores as finetuned_rowscores
from carveprep.utils.contracts import DatasetBlob, EvidenceMatrices, TrainingSet
from carveprep.utils.encoding import ordinal_encode

MIXTURE_TYPES = ("fd_violation", "typo", "missing", "label_noise")
FEATURE_MIXTURE_TYPES = ("fd_violation", "typo", "missing")   # every family except label noise
TEST_FRACTION = 0.30
SEQUENTIAL_BLOCKS = 10        # Number of contiguous blocks for sequential holdout.
Prepared = tuple[pd.DataFrame, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Split:
    """Training, reference and test records for tabular experiments."""
    train_df: pd.DataFrame        # Training rows with features and labels.
    y_train: np.ndarray           # clean labels of train_df as strings
    test_X: pd.DataFrame          # clean held-out features
    test_y: np.ndarray            # clean held-out labels as strings
    reference_df: pd.DataFrame    # clean reference frame, features and label


def sequential_indices(n: int, test_fraction: float = TEST_FRACTION,
                       blocks: int = SEQUENTIAL_BLOCKS) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the tail of each contiguous block of the sequence."""
    bounds = np.linspace(0, n, blocks + 1).astype(int)
    cuts = [(lo, hi - int(round(test_fraction * (hi - lo))), hi) for lo, hi in zip(bounds[:-1], bounds[1:])]
    return (np.concatenate([np.arange(lo, cut) for lo, cut, _ in cuts]),
            np.concatenate([np.arange(cut, hi) for _, cut, hi in cuts]))


def build_split(blob: DatasetBlob, seed: int, reference_rows: int = 200) -> Split:
    """Split off test rows and draw the reference sample from the remaining records."""
    train_idx, ref_idx, test_idx, clean, labels = _split_indices(blob, seed, reference_rows)
    return Split(train_df=clean.iloc[train_idx].reset_index(drop=True), y_train=labels[train_idx],
                 test_X=clean.iloc[test_idx][blob.feature_columns].reset_index(drop=True),
                 test_y=labels[test_idx],
                 reference_df=clean.iloc[ref_idx].reset_index(drop=True))


def _split_indices(blob: DatasetBlob, seed: int, reference_rows: int):
    """Return the split indices, source table and labels."""
    source = blob.clean if blob.clean is not None else blob.dirty
    clean = source.reset_index(drop=True)
    labels = clean[blob.label_column].astype(str).to_numpy()
    if blob.is_timeseries:
        fit_idx, test_idx = sequential_indices(len(clean), TEST_FRACTION)
    else:
        codes = pd.factorize(labels)[0]
        stratify = labels if (len(set(labels)) > 1 and np.bincount(codes).min() >= 2) else None
        fit_idx, test_idx = train_test_split(np.arange(len(clean)), test_size=TEST_FRACTION,
                                             random_state=seed, stratify=stratify)
    n_ref = min(int(reference_rows), int(0.4 * len(fit_idx)))
    assert n_ref >= 1, f"{blob.name} training part of {len(fit_idx)} records is too small for a reference frame"
    ref_labels = labels[fit_idx]
    ref_codes = pd.factorize(ref_labels)[0]
    ref_stratify = ref_labels if (len(set(ref_labels)) > 1
                                  and np.bincount(ref_codes).min() >= 2
                                  and n_ref >= len(set(ref_labels))) else None
    train_idx, ref_idx = train_test_split(fit_idx, test_size=n_ref, random_state=seed,
                                          stratify=ref_stratify)
    train_idx, ref_idx = np.sort(train_idx), np.sort(ref_idx)
    return train_idx, ref_idx, test_idx, clean, labels


def error_spec(error_type: str, rho: float) -> dict[str, float]:
    """Set each requested error family to rate ``rho``."""
    if error_type == "mixture":
        return {name: rho for name in MIXTURE_TYPES}
    if error_type == "feature_mixture":
        # Exclude label noise from the feature mixture.
        return {name: rho for name in FEATURE_MIXTURE_TYPES}
    if "+" in error_type:
        # A recipe of several families, each at rate rho, e.g. "heavy_outlier+label_pairflip".
        return {name: rho for name in error_type.split("+") if name}
    return {error_type: rho}


def hostable(spec: dict[str, float], frame: pd.DataFrame, fds: list[tuple[str, str]]) -> dict[str, float]:
    """Filter error families by available feature types and dependencies."""
    from carveprep.detectors.error_injector import hostable as feature_hostable
    return feature_hostable(spec, frame, fds)


LABEL_FAMILIES = ("label_noise", "label_pairflip")
PAIRFLIP_SALT = 6151          # the pair-flip draw is seeded by (data seed, salt)
REFERENCE_NOISE_SALT = 104729  # Offset the seed for reference-frame corruption.


def _hostable_extended(spec: dict[str, float], frame: pd.DataFrame,
                       fds: list[tuple[str, str]]) -> dict[str, float]:
    """Filter numeric and cross-column errors by their column requirements."""
    kept = hostable(spec, frame, fds)
    if any(k in kept for k in ("heavy_outlier", "unit_inconsistency", "cross_column_dependency")):
        from carveprep.detectors.error_injector import _numeric_columns
        numeric, text = _numeric_columns(frame), text_columns(frame)
        if not numeric:
            kept.pop("heavy_outlier", None)
            kept.pop("unit_inconsistency", None)
        if "cross_column_dependency" in kept and not (numeric and text
                                                      and frame[text[0]].dropna().nunique() >= 2):
            kept.pop("cross_column_dependency", None)
    return kept


def label_pairflip(frame: pd.DataFrame, rate: float, seed: int, label_column: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Map sampled labels to the next class in sorted order with wraparound."""
    out = frame.copy()
    values = out[label_column].dropna().unique().tolist()
    classes = sorted(values, key=lambda v: str(v))
    assert len(classes) >= 2, f"label column {label_column!r} has fewer than two observed classes"
    target = {str(c): classes[(i + 1) % len(classes)] for i, c in enumerate(classes)}
    rng = np.random.default_rng([int(seed), PAIRFLIP_SALT])
    rows = rng.choice(len(out), size=int(rate * len(out)), replace=False)
    out[label_column] = out[label_column].astype(object)
    loc = int(out.columns.get_loc(label_column))
    for r in rows:
        value = out.iat[int(r), loc]
        if str(value) in target:
            out.iat[int(r), loc] = target[str(value)]
    mask = np.zeros(out.shape, dtype=bool)
    mask[:, loc] = out[label_column].astype(str).to_numpy() != frame[label_column].astype(str).to_numpy()
    return out, mask


def inject_training(split: Split, spec: dict[str, float], seed: int,
                    fds: list[tuple[str, str]], label_column: str,
                    stats: dict | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Inject the specified feature and label errors into the training partition."""
    if not (set(spec) & {"label_pairflip", "heavy_outlier", "unit_inconsistency", "cross_column_dependency"}) \
            and stats is None:
        return _inject_training_default(split, spec, seed, fds, label_column)
    frame = split.train_df.copy()
    columns = list(frame.columns)
    truth = np.zeros(frame.shape, dtype=bool)
    features = [c for c in columns if c != label_column]
    requested = {k: v for k, v in spec.items() if k not in LABEL_FAMILIES and v > 0}
    feature_spec = _hostable_extended(requested, frame[features], fds)
    per_family: dict = {}
    if feature_spec:
        dirty_features, feature_mask = inject_mixture(frame[features], feature_spec, seed, fds, label_column)
        if stats is not None:
            per_family = _replay_mixture_counts(frame[features], feature_spec, seed, fds, label_column,
                                                dirty_features)
        frame = pd.concat([dirty_features, frame[[label_column]]], axis=1)[columns]
        truth[:, [columns.index(c) for c in features]] = feature_mask[features].to_numpy().astype(bool)
    label_rate = float(spec.get("label_noise", 0.0))
    if label_rate > 0:
        before = frame[label_column].astype(str).to_numpy()
        frame, label_mask = inject(frame, "label_noise", label_rate, seed + 1, label_column=label_column)
        truth |= label_mask.to_numpy().astype(bool)
        per_family["label_noise"] = int((frame[label_column].astype(str).to_numpy() != before).sum())
    pair_rate = float(spec.get("label_pairflip", 0.0))
    if pair_rate > 0:
        before = frame[label_column].astype(str).to_numpy()
        frame, pair_mask = label_pairflip(frame, pair_rate, seed, label_column)
        truth |= pair_mask
        per_family["label_pairflip"] = int((frame[label_column].astype(str).to_numpy() != before).sum())
    frame = frame.reset_index(drop=True)
    if stats is not None:
        stats.update(injection_stats(split.train_df, frame, truth, label_column))
        stats["families_requested"] = sorted(k for k, v in spec.items() if v > 0)
        stats["families_unhostable"] = sorted(k for k in requested if k not in feature_spec)
        stats["cells_per_family"] = per_family
    return frame, truth


def _replay_mixture_counts(features: pd.DataFrame, spec: dict[str, float], seed: int, fds, label_column,
                           expected: pd.DataFrame) -> dict:
    """Cells each family changed, by replaying ``inject_mixture`` step by step on a copy (same seeds)."""
    from carveprep.detectors.error_injector import feature_dependencies
    dirty = features.copy()
    counts: dict = {}
    for step, (error_type, rate) in enumerate(sorted(spec.items())):
        before = dirty.astype(str).to_numpy()
        targets = feature_dependencies(features, fds) if error_type == "fd_violation" and fds else [None]
        for k, fd in enumerate(targets):
            dirty, _ = inject(dirty, error_type, rate / len(targets), seed + 100 * step + k,
                              fd=fd, label_column=label_column)
        counts[error_type] = int((dirty.astype(str).to_numpy() != before).sum())
    assert dirty.astype(str).equals(expected.astype(str)), "the replay diverged from the injection"
    return counts


def injection_stats(clean: pd.DataFrame, dirty: pd.DataFrame, truth: np.ndarray, label_column: str) -> dict:
    """Actual cell and label error rates of a contaminated training table against its clean rows."""
    columns = list(clean.columns)
    li = columns.index(label_column)
    feature_cols = [j for j in range(len(columns)) if j != li]
    t = np.asarray(truth, dtype=bool)
    return {"n_rows": int(len(clean)), "n_feature_cells": int(len(clean) * len(feature_cols)),
            "feature_cells_changed": int(t[:, feature_cols].sum()),
            "cell_err_rate": round(float(t[:, feature_cols].mean()) if feature_cols else 0.0, 5),
            "label_err_rate": round(float(t[:, li].mean()), 5),
            "records_touched": int(t.any(axis=1).sum()),
            "columns_touched": {columns[j]: int(t[:, j].sum()) for j in range(len(columns)) if t[:, j].any()}}


def _inject_training_default(split: Split, spec: dict[str, float], seed: int,
                             fds: list[tuple[str, str]], label_column: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Apply the default feature corruption and label-noise rules."""
    frame = split.train_df.copy()
    columns = list(frame.columns)
    truth = np.zeros(frame.shape, dtype=bool)
    features = [c for c in columns if c != label_column]
    feature_spec = hostable({k: v for k, v in spec.items() if k != "label_noise" and v > 0},
                            frame[features], fds)
    if feature_spec:
        dirty_features, feature_mask = inject_mixture(frame[features], feature_spec, seed, fds, label_column)
        frame = pd.concat([dirty_features, frame[[label_column]]], axis=1)[columns]
        truth[:, [columns.index(c) for c in features]] = feature_mask[features].to_numpy().astype(bool)
    label_rate = float(spec.get("label_noise", 0.0))
    if label_rate > 0:
        frame, label_mask = inject(frame, "label_noise", label_rate, seed + 1, label_column=label_column)
        truth |= label_mask.to_numpy().astype(bool)
    return frame.reset_index(drop=True), truth


def _normalized_cell(value) -> str:
    """A cell as a comparison string: missing is '', a number is its float repr, text is stripped."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.lower() in ("nan", "none"):
        return ""
    try:
        return repr(float(text))
    except ValueError:
        return text


def native_training(blob: DatasetBlob, split: Split, seed: int, reference_rows: int,
                    stats: dict | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Select the dirty rows at the training indices of the paired table."""
    assert blob.clean is not None and blob.dirty is not None, f"{blob.name} ships no dirty version"
    train_idx = _split_indices(blob, seed, reference_rows)[0]
    clean = blob.clean.reset_index(drop=True)
    dirty_all = blob.dirty.reset_index(drop=True)[list(clean.columns)]
    clean_rows = clean.iloc[train_idx].reset_index(drop=True)
    assert clean_rows.astype(str).equals(split.train_df.astype(str)), "native split diverged from build_split"
    dirty_rows = dirty_all.iloc[train_idx].reset_index(drop=True)
    norm_clean = clean_rows.apply(lambda col: col.map(_normalized_cell)).to_numpy()
    norm_dirty = dirty_rows.apply(lambda col: col.map(_normalized_cell)).to_numpy()
    truth = norm_clean != norm_dirty
    pool = clean_rows.astype(object).copy()
    rows, cols = np.where(truth)
    for r, c in zip(rows, cols):
        pool.iat[int(r), int(c)] = dirty_rows.iat[int(r), int(c)]
    if stats is not None:
        stats.update(injection_stats(clean_rows, pool, truth, blob.label_column))
        stats["raw_string_cells_differing"] = int((clean_rows.astype(str).to_numpy()
                                                   != dirty_rows.astype(str).to_numpy()).sum())
        stats["families_requested"] = ["native"]
    return pool.reset_index(drop=True), truth


def noisy_reference(split: Split, rate: float, seed: int, fds: list[tuple[str, str]], label_column: str,
                    stats: dict | None = None) -> Split:
    """Apply the requested mixture to the reference frame using a separate seed."""
    from dataclasses import replace as dc_replace
    fake = dc_replace(split, train_df=split.reference_df)
    noisy, truth = inject_training(fake, error_spec("mixture", rate), seed + REFERENCE_NOISE_SALT, fds,
                                   label_column, stats=stats)
    return dc_replace(split, reference_df=noisy)


@dataclass
class StrategyContext:
    """Inputs, cached candidates and measurements for one preparation strategy."""
    blob: DatasetBlob
    split: Split
    dirty: pd.DataFrame            # contaminated training table, row-aligned with split.train_df
    truth: np.ndarray              # injected-cell mask of the training table
    cfg: CARVEPrepConfig
    adapter: object | None = None
    cleaning_fraction: float = 0.3
    # Select the adoption probe for the target consumer.
    consumer: ConsumerEnd = ConsumerEnd.TRAIN_SET
    info: dict = field(default_factory=dict)
    # Reuse evidence and fitted action values across CARVEPrep variants.
    scratch: dict = field(default_factory=dict)

    @property
    def budget(self) -> int:
        """Return the record budget rounded up to the next integer."""
        return int(math.ceil(self.cleaning_fraction * len(self.dirty)))


def reference_split(reference_df: pd.DataFrame, cfg: CARVEPrepConfig) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Split the reference frame into development and optional acceptance records."""
    from carveprep.core.adoption.adopt import acceptance_mask
    mask = acceptance_mask(len(reference_df), cfg.acceptance_fraction, cfg.seed)
    if mask is None:
        return reference_df, None
    return (reference_df[~mask].reset_index(drop=True), reference_df[mask].reset_index(drop=True))


def training_reference(split: Split, cfg: CARVEPrepConfig) -> pd.DataFrame:
    """Return the development records for early stopping."""
    return reference_split(split.reference_df, cfg)[0]


def fm_scorer_of(adapter, cfg: CARVEPrepConfig):
    """Return the column scorer for the TabPFN-v2 prior or None for other backends."""
    if cfg.prior_backend != PriorBackend.TABPFN_V2:
        return None
    assert adapter is not None, "the TABPFN_V2 prior backend needs a TabPFNv2Adapter"
    return adapter.per_cell_scorer


def training_blob(ctx: StrategyContext) -> DatasetBlob:
    """Build a dataset object from the contaminated training partition."""
    return DatasetBlob(name=ctx.blob.name, dirty=ctx.dirty, clean=None, fds=ctx.blob.fds,
                       label_column=ctx.blob.label_column, task_type=ctx.blob.task_type,
                       feature_columns=ctx.blob.feature_columns, domain=ctx.blob.domain,
                       config=ctx.blob.config)


def structural_only_evidence(ctx: StrategyContext) -> EvidenceMatrices:
    """Collect structural evidence with the cell prior set to zero."""
    prior = np.zeros(ctx.dirty.shape, dtype=float)
    cfg = ctx.cfg.with_updates(extra={**ctx.cfg.extra, "is_timeseries": ctx.blob.is_timeseries})
    return collect_evidence(ctx.dirty, ctx.blob.fds, cfg, prior)


def _triple(frame: pd.DataFrame, label_column: str, weight: np.ndarray) -> Prepared:
    """Return the training table, labels and sample weights."""
    return frame.reset_index(drop=True), frame[label_column].astype(str).to_numpy(), np.asarray(weight, dtype=float)


def run_nofix(ctx: StrategyContext) -> Prepared:
    """Return the contaminated training table unchanged."""
    return _triple(ctx.dirty, ctx.blob.label_column, np.ones(len(ctx.dirty)))


def run_clean(ctx: StrategyContext) -> Prepared:
    """Return the uncontaminated training partition."""
    return _triple(ctx.split.train_df, ctx.blob.label_column, np.ones(len(ctx.dirty)))


def run_prior_only(ctx: StrategyContext) -> Prepared:
    """Rank records by the label-conditional prior and delete the top f fraction."""
    frame = ctx.dirty
    score = record_prior(frame[ctx.blob.feature_columns], frame[ctx.blob.label_column].astype(str).to_numpy(),
                         ctx.cfg.prior_backend, ctx.cfg.prior_k_folds, ctx.cfg.seed, ctx.cfg.device,
                         fm_scorer_of(ctx.adapter, ctx.cfg))
    weight = np.ones(len(frame))
    weight[np.argsort(-np.asarray(score, dtype=float))[: ctx.budget]] = 0.0
    return _triple(frame, ctx.blob.label_column, weight)


def run_structural_only(ctx: StrategyContext) -> Prepared:
    """Rank by FD scores plus a duplicate bonus and write validated FD repairs within budget.

    By default, delete a selected record if at least two unresolved scores reach 0.5.
    """
    evidence = structural_only_evidence(ctx)
    frame = ctx.dirty.copy().astype(object)
    gated = evidence.gate_passed & (evidence.error_type == int(ErrorType.FD_VIOLATION))
    unresolved = ((evidence.structural_evidence >= ctx.cfg.suspect_threshold) & ~gated).sum(axis=1)
    in_budget = np.argsort(-evidence.structural_evidence.sum(axis=1))[: ctx.budget]
    weight = np.ones(len(frame))
    for i in in_budget:
        for j in np.flatnonzero(gated[i]):
            frame.iat[int(i), int(j)] = evidence.candidate[i, j]
        if unresolved[i] >= ctx.cfg.delete_min_unresolved:
            weight[i] = 0.0
    return _triple(frame, ctx.blob.label_column, weight)


def _carveprep_prefix(ctx: StrategyContext, cfg: CARVEPrepConfig, blob: DatasetBlob) -> tuple[EvidenceMatrices, CARVEPrepConfig]:
    """Reuse evidence and action values only for matching inputs, independently of adoption settings."""
    key = (
        id(blob.dirty), id(blob.clean), id(ctx.split.reference_df), id(ctx.adapter),
        blob.label_column, blob.task_type, blob.is_timeseries, tuple(blob.feature_columns), tuple(blob.fds),
        cfg.seed, cfg.device, cfg.acceptance_fraction, cfg.extra.get("is_timeseries", False),
        cfg.prior_backend, cfg.prior_k_folds, cfg.prior_max_rows, cfg.cell_prior, cfg.prior_reducible,
        cfg.label_after_repair, cfg.label_contradiction_ratio, cfg.label_contradiction_prob,
        cfg.label_contradiction_z2, cfg.mine_dependencies, cfg.mine_purity, cfg.mine_min_groups,
        cfg.mine_max_dependencies, cfg.model_repair, cfg.ltt_alpha, cfg.ltt_delta,
        cfg.min_fd_support, cfg.min_fd_margin, cfg.min_witness_group, cfg.dominant_share,
        cfg.typo_min_count, cfg.typo_max_edit_distance, cfg.typo_max_cardinality, cfg.typo_count_ratio,
        cfg.robust_z, cfg.mad_scale, cfg.min_ts_points, cfg.action_rule, cfg.state_influence,
        cfg.value_episodes, cfg.value_inject_rate, cfg.value_inject_families,
        cfg.weighted_probe, cfg.probe_draws, cfg.min_weight,
    )
    cache = ctx.scratch.setdefault("carveprep_prefix", {})
    if key not in cache:
        model = CARVEPrep(cfg=cfg, adapter=ctx.adapter)
        evidence = model.collect(blob, reference_split(ctx.split.reference_df, cfg)[0])
        action_values = model._action_values(blob, cfg, evidence) if cfg.action_rule == "value" else None
        cache[key] = (evidence, action_values)
    evidence, action_values = cache[key]
    if cfg.action_rule == "value":
        cfg = cfg.with_updates(extra={**cfg.extra, "action_values": action_values})
    elif "action_values" in cfg.extra:
        cfg = cfg.with_updates(extra={name: value for name, value in cfg.extra.items() if name != "action_values"})
    return evidence, cfg


def _run_carveprep(ctx: StrategyContext, cfg: CARVEPrepConfig) -> Prepared:
    """Shared body of the two CARVEPrep arms: allocate under the shared budget, then execute the actions."""
    blob = training_blob(ctx)
    evidence, cfg = _carveprep_prefix(ctx, cfg, blob)
    development, acceptance = reference_split(ctx.split.reference_df, cfg)
    result = CARVEPrep(cfg=cfg, adapter=ctx.adapter).allocate(blob, reference_frame=development,
                                                            evidence=evidence, consumer=ctx.consumer,
                                                            acceptance_frame=acceptance)
    training = execute_training_actions(result, blob.label_column, blob.feature_columns)
    ctx.info.update(result.counts())
    ctx.info["n_repair_downweighted"] = int(result.n_repair_downweighted)
    ctx.info["chosen_policy"] = result.chosen_policy
    ctx.info["_records"] = _record_table(result, cfg)
    # Save the configuration with the cell outputs.
    ctx.info["config"] = {key: (getattr(cfg, key).value if hasattr(getattr(cfg, key), "value") else getattr(cfg, key))
                          for key in ("adoption_rule", "adopt_eps", "adopt_delta", "acceptance_fraction", "adoption_topk",
                                      "probe_seeds", "weighted_probe", "probe_draws", "probe_context_sampling",
                                      "prior_downweight_candidate", "action_menu", "label_after_repair",
                                      "cleaning_fractions", "seed", "train_seed")}
    switches = {key: getattr(cfg, key) for key in ("candidate_pool", "adoption_finalists", "adoption_stage",
                                                   "value_inject_families")}
    if switches != {"candidate_pool": "main", "adoption_finalists": 0, "adoption_stage": "two_stage",
                    "value_inject_families": ""}:
        ctx.info["config"].update(switches)        # Record the active configuration switches.
    if cfg.external_repair_sources:
        ctx.info["config"]["external_repair_sources"] = cfg.external_repair_sources
    if cfg.external_repair_capped:
        ctx.info["config"]["external_repair_capped"] = True
    ctx.info["candidate_scores"] = {k: (None if v is None else float(v))
                                    for k, v in result.candidate_scores.items()}
    ctx.info["n_training_records"] = int(len(training.X))
    ctx.info["n_repaired_cells"] = int(training.n_repaired_cells)
    return _triple(result.repaired, blob.label_column, result.sample_weight)


def _record_table(result, cfg: CARVEPrepConfig) -> pd.DataFrame:
    """Collect the action, weight, score and label diagnostics for each record."""
    table = pd.DataFrame({"action": np.asarray(result.action, dtype=int),
                          "sample_weight": np.asarray(result.sample_weight, dtype=float),
                          "record_score": np.asarray(result.record_score, dtype=float)})
    evidence = result.evidence
    if evidence is not None:
        table["n_suspect"] = np.asarray(evidence.suspect, dtype=bool).sum(axis=1)
        table["n_gated"] = np.asarray(evidence.gate_passed, dtype=bool).sum(axis=1)
        if evidence.label_contradicted is not None:
            table["label_contradicted"] = np.asarray(evidence.label_contradicted, dtype=bool)
        if evidence.record_prior is not None:
            table["record_prior"] = np.asarray(evidence.record_prior, dtype=float)
    values = cfg.extra.get("action_values")
    if values is not None and np.asarray(values).shape == (len(table), 4):
        for name, column in zip(("v_retain", "v_downweight", "v_repair", "v_delete"), np.asarray(values, dtype=float).T):
            table[name] = column
    return table


def _absorbed_candidates(ctx: StrategyContext) -> dict | None:
    """Prepare and cache the requested baseline candidates once per cell."""
    names = ctx.cfg.extra.get("absorb_baselines")
    if not names:
        return None
    cache = ctx.scratch.setdefault("extra_candidates", {})
    if any(f"absorb_{name}" not in cache for name in names):
        from posttrain.tabpfn_lane.baselines import run_baseline
        for name in names:
            key = f"absorb_{name}"
            if key not in cache:
                prepared = run_baseline(name, ctx)
                cache[key] = (prepared[0], prepared[2])
    return cache


# Cached baseline tables and selection fractions
MAIN_BASELINES = ("activeclean", "picket", "cleanlab", "prior_align", "raha_baran", "boostclean", "jellyfish",
                  "dsir", "el2n", "rho_loss", "influence", "dataoob", "herding", "grand")
GRID_SELECTION = ("dsir", "el2n", "rho_loss", "influence", "dataoob", "herding", "grand", "forgetting")
GRID_FRACTIONS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


def _csv_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """A frame as the artifact csv stores it: written by ``to_csv`` and read back as strings."""
    import io
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer, dtype=str, keep_default_na=False)


def _cached_table(root: str, key: dict, method: str):
    """Path of a cached prepared table ``<root>/<dataset>/rho<rho>/seed<seed>/<method>/train.csv`` or None."""
    from pathlib import Path
    path = (Path(root) / str(key["dataset"]) / f"rho{key['rho']}" / f"seed{key['seed']}" / method / "train.csv")
    return path if path.exists() else None


MAX_DROPPED_RECORDS = 5              # Represent dropped records with zero weights.


def _align_row_dropping(cached: pd.DataFrame, dirty: pd.DataFrame, columns: list, label: str) -> tuple:
    """Align the remaining rows to the input in order by maximizing matching cells."""
    a, b = dirty[columns].to_numpy(), cached[columns].to_numpy()
    n, m, k = len(a), len(b), len(a) - len(b)
    score = np.full((m + 1, k + 1), -1, dtype=np.int64)
    score[0, :] = 0
    for j in range(1, m + 1):
        for s in range(k + 1):
            take = score[j - 1, s] + int((a[j - 1 + s] == b[j - 1]).sum())
            skip = score[j, s - 1] if s > 0 else -1
            score[j, s] = max(take, skip)
    keep, j, s = [], m, k
    while j > 0:
        if s > 0 and score[j, s] == score[j, s - 1]:
            s -= 1
        else:
            keep.append(j - 1 + s)
            j -= 1
    keep = keep[::-1]
    dropped = sorted(set(range(n)) - set(keep))
    full = pd.DataFrame("", index=range(n), columns=cached.columns, dtype=object)
    full.iloc[keep] = cached.to_numpy()
    for d in dropped:
        full.loc[d, columns] = dirty.iloc[d][columns].to_numpy()
        full.loc[d, "__sample_weight__"] = "0"
        full.loc[d, "__label__"] = str(dirty.iloc[d][label])
    return full, dropped


def cached_candidates(ctx: StrategyContext) -> dict:
    """Check the cached NoFix table against the current split and load aligned baseline candidates."""
    spec = ctx.cfg.extra.get("absorb_cached") or {}
    roots, methods, key = list(spec.get("roots") or []), list(spec.get("methods") or MAIN_BASELINES), spec.get("key")
    assert roots and key, "absorb_cached needs roots and the cell key"
    cache = ctx.scratch.get("cached_candidates")
    if cache is not None:
        return cache
    label = ctx.blob.label_column
    dirty_str = _csv_strings(ctx.dirty)
    columns = list(ctx.dirty.columns)
    nofix_path = next((p for p in (_cached_table(r, key, "nofix") for r in roots) if p is not None), None)
    assert nofix_path is not None, f"no cached nofix table under {roots} to verify the cell against"
    nofix = pd.read_csv(nofix_path, dtype=str, keep_default_na=False)
    assert list(nofix.columns[:len(columns)]) == columns and len(nofix) == len(dirty_str), \
        f"cached nofix {nofix_path} has a different shape than this cell's table"
    mismatch = int((nofix[columns].to_numpy() != dirty_str[columns].to_numpy()).sum())
    assert mismatch == 0, f"cached nofix {nofix_path} differs from this cell's contaminated table in {mismatch} cells"
    report: dict = {"verified_against": str(nofix_path)}
    out: dict = {}
    for method in methods:
        path = next((p for p in (_cached_table(r, key, method) for r in roots) if p is not None), None)
        if path is None:
            report[method] = {"excluded": "no cached table"}
            continue
        cached = pd.read_csv(path, dtype=str, keep_default_na=False)
        if 0 < len(dirty_str) - len(cached) <= MAX_DROPPED_RECORDS and all(c in cached.columns for c in columns):
            cached, dropped = _align_row_dropping(cached, dirty_str, columns, label)
            report[f"{method}_dropped_records"] = dropped
        if len(cached) != len(dirty_str) or not all(c in cached.columns for c in columns):
            report[method] = {"excluded": f"{len(cached)} cached records against {len(dirty_str)}", "path": str(path)}
            continue
        weights = cached["__sample_weight__"].astype(float).to_numpy()
        diff = cached[columns].to_numpy() != dirty_str[columns].to_numpy()
        table = ctx.dirty.astype(object).copy()
        rows, cols = np.where(diff)
        for r, c in zip(rows, cols):
            table.iat[int(r), int(c)] = cached.iat[int(r), int(cached.columns.get_loc(columns[int(c)]))]
        out[f"bl_{method}"] = (table, weights)
        report[method] = {"path": str(path), "cells_changed": int(diff.sum()),
                          "label_column_matches": bool((cached["__label__"].to_numpy()
                                                        == cached[label].to_numpy()).all()),
                          "deleted": int((weights <= 0).sum()), "downweighted": int(((weights > 0) & (weights < 1)).sum())}
    ctx.info["absorb_cached"] = report
    ctx.scratch["cached_candidates"] = out
    return out


def selection_grid_candidates(ctx: StrategyContext, existing: dict) -> dict:
    """Build selection candidates for the requested methods and fraction grid."""
    from posttrain.tabpfn_lane.baselines import load_baseline
    if "grid_candidates" in ctx.scratch:
        return ctx.scratch["grid_candidates"]
    blob = training_blob(ctx)
    out, report = {}, {}
    for method in GRID_SELECTION:
        clean_fn = load_baseline(method)
        for fraction in GRID_FRACTIONS:
            output = clean_fn(ctx.dirty, blob.fds, blob, ctx.split.reference_df, budget_fraction=fraction,
                              seed=ctx.cfg.seed)
            weights = np.asarray(output["sample_weight"], dtype=float).reshape(-1)
            twin = existing.get(f"bl_{method}")
            if twin is not None and np.array_equal(np.asarray(twin[1], dtype=float), weights):
                report[f"{method}@{fraction}"] = "same as the absorbed table"
                continue
            out[f"blg_{method}@{fraction}"] = (ctx.dirty, weights)
            report[f"{method}@{fraction}"] = int((weights <= 0).sum())
    ctx.info["selection_grid"] = report
    ctx.scratch["grid_candidates"] = out
    return out


def _pool_candidates(ctx: StrategyContext, cfg: CARVEPrepConfig) -> CARVEPrepConfig:
    """Add cached baselines and selection policies according to the pool setting."""
    extra = dict(cfg.extra.get("extra_candidates") or {})
    if cfg.extra.get("absorb_cached"):
        extra.update(cached_candidates(ctx))
    if cfg.candidate_pool == "baselines_grid":
        extra.update(selection_grid_candidates(ctx, extra))
    report: dict = {}
    ctx.info["pool_report"] = report
    tables = {}
    for source in external_sources(cfg.external_repair_sources):
        pair = extra.get(f"bl_{source}")
        if pair is None:
            raise ValueError(f"external source {source!r} has no aligned cached table: "
                             f"{ctx.info.get('absorb_cached', {}).get(source)}")
        tables[source] = pair
    if tables:
        return cfg.with_updates(extra={**cfg.extra, "extra_candidates": extra, "pool_report": report,
                                       "external_repair_tables": tables})
    return cfg.with_updates(extra={**cfg.extra, "extra_candidates": extra, "pool_report": report})


def run_carveprep(ctx: StrategyContext) -> Prepared:
    """Compare CARVEPrep candidate tables on the reference records."""
    cfg = ctx.cfg.with_updates(cleaning_fractions=_spectrum_fractions(ctx))
    absorbed = _absorbed_candidates(ctx)
    if absorbed:
        cfg = cfg.with_updates(extra={**cfg.extra, "extra_candidates": absorbed})
    if cfg.candidate_pool != "main" or cfg.extra.get("absorb_cached"):
        cfg = _pool_candidates(ctx, cfg)
    return _run_carveprep(ctx, cfg)


def run_carveprep_topk(ctx: StrategyContext) -> Prepared:
    """Post-train the shortlisted candidates and NoFix for the adoption comparison."""
    cfg = ctx.cfg.with_updates(cleaning_fractions=_spectrum_fractions(ctx),
                               adoption_probe="finetune")
    absorbed = _absorbed_candidates(ctx)
    if absorbed:
        cfg = cfg.with_updates(extra={**cfg.extra, "extra_candidates": absorbed})
    return _run_carveprep(ctx, cfg)


def _spectrum_fractions(ctx: StrategyContext) -> tuple[float, ...]:
    """Return the configured cleaning fractions up to the record budget."""
    grid = ctx.cfg.extra.get("spectrum_fractions") or (ctx.cleaning_fraction,)
    return tuple(f for f in grid if f <= ctx.cleaning_fraction) or (ctx.cleaning_fraction,)


def run_repairall(ctx: StrategyContext) -> Prepared:
    """Write every gate-verified candidate, regardless of the record's action."""
    table, weight = repairall_policy(ctx.dirty, structural_only_evidence(ctx))
    weight = np.ones(len(table)) if weight is None else np.asarray(weight, dtype=float)
    return _triple(table, ctx.blob.label_column, weight)


def run_deleteall(ctx: StrategyContext) -> Prepared:
    """Delete every record carrying a suspect cell."""
    table, weight = deleteall_policy(ctx.dirty, structural_only_evidence(ctx))
    return _triple(table, ctx.blob.label_column, np.asarray(weight, dtype=float))


def run_downweightall(ctx: StrategyContext) -> Prepared:
    """Set the minimum weight on the rows flagged by DeleteAll."""
    table, weight = deleteall_policy(ctx.dirty, structural_only_evidence(ctx))
    weight = np.where(np.asarray(weight, dtype=float) <= 0, ctx.cfg.min_weight, 1.0)
    return _triple(table, ctx.blob.label_column, weight)


def run_random_delete(ctx: StrategyContext) -> Prepared:
    """Delete a uniform random sample within the record budget."""
    weight = np.ones(len(ctx.dirty))
    victims = np.random.default_rng(ctx.cfg.seed).choice(len(ctx.dirty), size=min(ctx.budget, len(ctx.dirty)),
                                                         replace=False)
    weight[victims] = 0.0
    return _triple(ctx.dirty, ctx.blob.label_column, weight)


STRATEGIES: dict[str, Callable[[StrategyContext], Prepared]] = {
    "nofix": run_nofix, "clean": run_clean, "prior_only": run_prior_only,
    "structural_only": run_structural_only, "carveprep": run_carveprep, "carveprep_topk": run_carveprep_topk,
    "repairall": run_repairall, "deleteall": run_deleteall, "downweightall": run_downweightall,
    "random_delete": run_random_delete,
}


# These strategies use the contaminated table and its constraints.
NO_REFERENCE_ARMS = frozenset({"nofix", "repairall", "deleteall", "downweightall", "random_delete"})


def gt_records_used(name: str, ctx: StrategyContext) -> int:
    """Count the clean records available to the selected strategy."""
    if name == "clean":
        return int(len(ctx.split.train_df))
    if name in NO_REFERENCE_ARMS:
        return 0
    return int(len(ctx.split.reference_df))


def action_counts(dirty: pd.DataFrame, prepared: pd.DataFrame, weight: np.ndarray) -> dict[str, int]:
    """Count record actions and cell edits in the prepared table."""
    changed = prepared.astype(str).to_numpy() != dirty.astype(str).to_numpy()
    w = np.asarray(weight, dtype=float)
    return {"n_rows": int(len(dirty)), "n_repaired": int(changed.any(axis=1).sum()),
            "n_deleted": int((w <= 0).sum()), "n_downweighted": int(((w > 0) & (w < 1)).sum()),
            "n_acted": int((changed.any(axis=1) | (w < 1)).sum()), "cells_changed": int(changed.sum())}


def _label_codes(*label_arrays: np.ndarray) -> list[np.ndarray]:
    """One shared label vocabulary across training, reference and test labels."""
    as_str = [np.asarray(a).astype(str) for a in label_arrays]
    vocabulary = {v: i for i, v in enumerate(pd.Index(np.concatenate(as_str)).unique())}
    return [np.array([vocabulary[v] for v in a], dtype=int) for a in as_str]


class DegenerateArm(RuntimeError):
    """The prepared table has too few records or classes for the selected consumer."""


def majority_class_accuracy(train_y: np.ndarray, test_y: np.ndarray) -> float:
    """Score the majority training label, using the test majority if no training rows remain."""
    labels = np.asarray(train_y).astype(str)
    truth = np.asarray(test_y).astype(str)
    if labels.size == 0:
        values, counts = np.unique(truth, return_counts=True)
        return float(counts.max() / counts.sum())
    values, counts = np.unique(labels, return_counts=True)
    return float((truth == values[int(np.argmax(counts))]).mean())


def balanced_correctness(correct: np.ndarray, truth: np.ndarray) -> float:
    """Mean class recall from the same predictions used for accuracy."""
    truth = np.asarray(truth)
    return float(np.mean([np.asarray(correct)[truth == c].mean() for c in np.unique(truth)]))


def icl_accuracy(adapter, train_df: pd.DataFrame, y: np.ndarray, w: np.ndarray,
                 test: tuple[pd.DataFrame, np.ndarray], diagnostics: dict | None = None) -> float:
    """Inference-side consumer: the surviving records become the in-context support set."""
    test_X, test_y = test
    features = list(test_X.columns)
    keep = np.flatnonzero(np.asarray(w, dtype=float) > 0)
    support_enc, test_enc = ordinal_encode(train_df.iloc[keep][features].astype(str), test_X.astype(str))
    counts = support_replay_plan(np.asarray(w, dtype=float)[keep])
    support_X, support_y = expand_support(pd.DataFrame(support_enc, columns=features),
                                          np.asarray(y).astype(str)[keep], counts)
    if len(support_X) < 2:
        raise DegenerateArm(f"{len(support_X)} replayed records left for the support set consumer")
    adapter.fit_icl(support_X.to_numpy(), support_y)
    predicted = np.asarray(adapter.predict(test_enc)).astype(str)
    correct = (predicted == np.asarray(test_y).astype(str)).astype(float)
    if diagnostics is not None:
        diagnostics["balanced_acc"] = balanced_correctness(correct, test_y)
    return float(correct.mean())


class ConsumerFrames(NamedTuple):
    """The prepared table, the reference frame and the test frame under one shared encoding."""
    support_X: pd.DataFrame       # surviving records of the prepared table, encoded
    support_y: np.ndarray         # their labels as class codes
    keep: np.ndarray              # positions of the surviving records in the prepared table
    reference_X: pd.DataFrame     # clean reference frame, encoded
    reference_y: np.ndarray       # reference labels as class codes
    test_X: pd.DataFrame          # clean held-out features, encoded
    test_y: np.ndarray            # held-out labels as class codes


def consumer_frames(train_df: pd.DataFrame, y: np.ndarray, w: np.ndarray,
                    reference: tuple[pd.DataFrame, np.ndarray],
                    test: tuple[pd.DataFrame, np.ndarray]) -> ConsumerFrames:
    """Encode retained rows, reference records and test features with a shared vocabulary."""
    reference_X, reference_y = reference
    test_X, test_y = test
    features = list(test_X.columns)
    train_enc, reference_enc, test_enc = ordinal_encode(train_df[features].astype(str),
                                                        reference_X[features].astype(str), test_X.astype(str))
    y_train, y_reference, y_test = _label_codes(y, reference_y, test_y)
    keep = np.flatnonzero(np.asarray(w, dtype=float) > 0)
    if keep.size < 2:
        raise DegenerateArm(f"{keep.size} records left for the training-set consumer")
    return ConsumerFrames(support_X=pd.DataFrame(train_enc[keep], columns=features),
                          support_y=y_train[keep], keep=keep,
                          reference_X=pd.DataFrame(reference_enc, columns=features),
                          reference_y=y_reference,
                          test_X=pd.DataFrame(test_enc, columns=features), test_y=y_test)


def training_seed(cfg: CARVEPrepConfig, train_seed: int | None = None) -> int:
    """The seed of a final post-training run: the explicit one, else ``cfg.train_seed``, else ``cfg.seed``."""
    if train_seed is not None:
        return int(train_seed)
    return int(cfg.train_seed) if int(cfg.train_seed) >= 0 else int(cfg.seed)


def finetune_accuracy(train_df: pd.DataFrame, y: np.ndarray, w: np.ndarray,
                      reference: tuple[pd.DataFrame, np.ndarray], test: tuple[pd.DataFrame, np.ndarray],
                      cfg: CARVEPrepConfig, lora: bool = False, diagnostics: dict | None = None,
                      train_seed: int | None = None) -> float:
    """Post-train TabPFN-v2 on weighted records and evaluate the test split."""
    frames = consumer_frames(train_df, y, w, reference, test)
    training = TrainingSet(X=frames.support_X, y=frames.support_y,
                           sample_weight=np.asarray(w, dtype=float)[frames.keep], kept_index=frames.keep)
    seed = training_seed(cfg, train_seed)
    outcome = finetune_tabpfn(training, cfg, (frames.reference_X, frames.reference_y), lora, seed)
    if diagnostics is not None and diagnostics.get("_want_predictions"):
        # Compute predicted classes and per-record correctness from the probability matrix.
        from carveprep.training.finetune_loop import icl_predictions
        payload = icl_predictions(outcome, frames.support_X, frames.support_y, frames.test_X, frames.test_y)
        correct = payload["correct"]
        vocabulary = np.asarray(pd.Index(np.concatenate([np.asarray(a).astype(str)
                                                         for a in (y, reference[1], test[1])])).unique()).astype(str)
        to_label = lambda codes: vocabulary[np.asarray(payload["classes"])[np.asarray(codes, dtype=int)].astype(int)]
        y_true, y_pred = to_label(payload["y_true"]), to_label(payload["y_pred"])
        assert np.array_equal(y_true, np.asarray(test[1]).astype(str)), "prediction labels lost their alignment"
        assert np.array_equal((y_pred == y_true).astype(float), correct), "decoded predictions disagree"
        diagnostics["_predictions"] = {"y_true": y_true, "y_pred": y_pred,
                                       "proba": payload["proba"].astype(np.float32),
                                       "proba_labels": to_label(payload["proba_codes"])}
    else:
        correct = finetuned_rowscores(outcome, frames.support_X, frames.support_y,
                                     frames.test_X, frames.test_y)
    if diagnostics is not None:
        diagnostics["balanced_acc"] = balanced_correctness(correct, frames.test_y)
        diagnostics["ref_acc"] = float(max(outcome.ref_acc_curve)) if outcome.ref_acc_curve else float("nan")
        diagnostics["best_epoch"] = int(outcome.best_epoch)
        diagnostics["train_seed"] = seed
        diagnostics["train_seconds"] = round(float(outcome.wall_seconds), 2)
    return float(correct.mean())


def posttrained_accuracy(outcome, train_df: pd.DataFrame, y: np.ndarray, w: np.ndarray,
                         reference: tuple[pd.DataFrame, np.ndarray],
                         test: tuple[pd.DataFrame, np.ndarray]) -> float:
    """Evaluate an existing post-trained model on the held-out test records."""
    frames = consumer_frames(train_df, y, w, reference, test)
    return float(evaluate_finetuned(outcome, frames.support_X, frames.support_y,
                                    frames.test_X, frames.test_y))
