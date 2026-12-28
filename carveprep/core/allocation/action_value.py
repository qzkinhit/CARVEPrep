"""Estimate action values from controlled perturbations of the working table."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from carveprep.config import Action, ErrorType, CARVEPrepConfig
from carveprep.utils.contracts import EvidenceMatrices
from carveprep.utils.encoding import ordinal_encode
from carveprep.utils.normalize import normalize_to_01

N_ACTIONS = 4
FEATURE_NAMES = (
    "tier_max", "tier_sum", "n_gated", "n_unresolved", "n_suspect", "record_prior",
    "structural_mass", "prior_mass", "col_error_rate", "class_frequency", "coverage_rarity",
    "is_fd", "is_missing", "is_format", "is_typo", "is_outlier", "influence_score",
)


def influence_deficit(features: pd.DataFrame, labels: pd.Series, reference_features: pd.DataFrame,
                      reference_labels: pd.Series, seed: int) -> np.ndarray:
    """Compute the normalized deficit in observed-label log probability."""
    from benchmark.Methods.selection.scorers import Pool, Reference, _reference_own_label_logprob
    from benchmark.Methods.selection.selection import _standardize

    pool_x, reference_x = _standardize(*ordinal_encode(features.astype(str),
                                                       reference_features.astype(str)))
    n = len(features)
    codes, uniques = pd.factorize(pd.concat([pd.Series(labels).astype(str),
                                             pd.Series(reference_labels).astype(str)],
                                            ignore_index=True))
    log_probability = _reference_own_label_logprob(
        Pool(X=pool_x), codes[:n], Reference(X=reference_x, y=codes[n:]), seed)
    return np.clip(-log_probability / np.log(max(2, len(uniques))), 0.0, 1.0)


def record_features(frame: pd.DataFrame, evidence: EvidenceMatrices, label: pd.Series | None,
                    unresolved: np.ndarray, state_influence: bool = False) -> np.ndarray:
    """Assemble a row of state features for each record."""
    suspect = evidence.suspect
    tier = evidence.tier
    n = len(frame)
    prior = np.zeros(n) if evidence.record_prior is None else np.asarray(evidence.record_prior, float)
    col_error_rate = suspect.mean(axis=0)
    per_record_col_rate = np.where(suspect.any(axis=1), (suspect * col_error_rate).sum(axis=1)
                                   / np.maximum(suspect.sum(axis=1), 1), 0.0)
    if label is None:
        class_frequency = np.ones(n)
    else:
        counts = label.astype(str).value_counts(normalize=True)
        class_frequency = label.astype(str).map(counts).to_numpy(dtype=float)
    encoded = ordinal_encode(frame.astype(str))[0]
    rarity = np.zeros(n)
    for j in range(encoded.shape[1]):
        values, counts = np.unique(encoded[:, j], return_counts=True)
        share = dict(zip(values.tolist(), (counts / counts.sum()).tolist()))
        rarity += np.array([1.0 - share[v] for v in encoded[:, j].tolist()])
    rarity = normalize_to_01(rarity)
    columns = [
        tier.max(axis=1), normalize_to_01(tier.sum(axis=1)), evidence.gate_passed.sum(axis=1),
        unresolved.sum(axis=1), suspect.sum(axis=1), prior,
        normalize_to_01((evidence.structural_evidence * suspect).sum(axis=1)),
        normalize_to_01((evidence.prior_score * suspect).sum(axis=1)),
        per_record_col_rate, class_frequency, rarity,
    ]
    for family in (ErrorType.FD_VIOLATION, ErrorType.MISSING, ErrorType.FORMAT, ErrorType.TYPO,
                   ErrorType.OUTLIER):
        columns.append((evidence.error_type == family).any(axis=1).astype(float))
    influence = (np.asarray(evidence.influence_score, float)
                 if state_influence and evidence.influence_score is not None else np.zeros(n))
    columns.append(influence)
    return np.column_stack(columns).astype(float)


@dataclass
class ActionValueModel:
    """Four regressors, one per action, predicting the utility delta of applying it to a record."""
    models: list
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predicted utility delta per record and action, shape (n, 4)."""
        assert features.shape[1] == len(self.feature_names), "feature width does not match the model"
        return np.column_stack([model.predict(features) for model in self.models])


def _probe_utility(train_x: np.ndarray, train_y: np.ndarray, weight: np.ndarray,
                   reference_x: np.ndarray, reference_y: np.ndarray, adapter=None,
                   weighted: bool = False, draws: int = 1, seed: int = 0) -> float:
    """Measure the reference accuracy of a probe fitted to the weighted table."""
    keep = weight > 0
    if keep.sum() < 5 or np.unique(train_y[keep]).size < 2:
        return float("nan")
    if adapter is None:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=300).fit(train_x[keep], train_y[keep],
                                                     sample_weight=weight[keep])
        return float((model.predict(reference_x) == reference_y).mean())
    from carveprep.inference.support_replay import support_replay_plan, weighted_inclusion_draws
    if weighted:
        # Weights set the base probabilities before the per-class minimum is applied.
        utilities = []
        for positions in weighted_inclusion_draws(weight, train_y, draws, seed):
            if positions.size < 5 or np.unique(train_y[positions]).size < 2:
                continue
            adapter.fit_icl(train_x[positions], train_y[positions])
            predicted = np.asarray(adapter.predict(reference_x)).astype(str)
            utilities.append(float((predicted == reference_y.astype(str)).mean()))
        return float(np.mean(utilities)) if utilities else float("nan")
    counts = support_replay_plan(weight[keep])
    positions = np.repeat(np.flatnonzero(keep), counts)
    if positions.size < 5 or np.unique(train_y[positions]).size < 2:
        return float("nan")
    adapter.fit_icl(train_x[positions], train_y[positions])
    predicted = np.asarray(adapter.predict(reference_x)).astype(str)
    return float((predicted == reference_y.astype(str)).mean())


def fit_action_values(table: pd.DataFrame, label_column: str, feature_columns: list[str],
                      fds: list[tuple[str, str]], cfg: CARVEPrepConfig,
                      n_episodes: int = 24, rate: float = 0.3,
                      subsets_per_action: int = 3, adapter=None) -> ActionValueModel:
    """Fit on synthetic errors injected into input records, with both prior features set to zero.

    Repair trials splice treated rows from the encoding of the fully repaired pool into the
    original encoding. Untreated rows and the reference portion retain their original codes.
    """
    from lightgbm import LGBMRegressor
    from sklearn.model_selection import train_test_split

    from carveprep.core.evidence.typed_channels import collect_evidence
    from carveprep.core.allocation.record_allocator import unresolved_structural
    from carveprep.detectors.error_injector import hostable, inject, inject_mixture

    rows_x: list[np.ndarray] = []
    rows_y: list[np.ndarray] = []
    rows_a: list[np.ndarray] = []
    rng = np.random.default_rng(cfg.seed)
    spec = {"fd_violation": rate, "typo": rate, "missing": rate, "label_noise": rate}
    if cfg.value_inject_families:
        spec = {name: rate for name in str(cfg.value_inject_families).split("+") if name}
    for _episode in range(n_episodes):
        seed = int(rng.integers(0, 10_000))
        train_idx, ref_idx = train_test_split(np.arange(len(table)), test_size=0.3, random_state=seed)
        train, reference = table.iloc[train_idx].reset_index(drop=True), table.iloc[ref_idx]
        # Inject feature errors and label noise in separate columns.
        feature_spec = hostable({k: v for k, v in spec.items() if k != "label_noise"},
                                train[feature_columns], fds)
        dirty_features, mask = inject_mixture(train[feature_columns], feature_spec, seed, fds, None)
        dirty = pd.concat([dirty_features, train[[label_column]]], axis=1)[list(train.columns)]
        if "label_noise" in spec:
            dirty, _label_mask = inject(dirty, "label_noise", spec["label_noise"], seed + 1,
                                        label_column=label_column)
        else:
            _label_mask = None
        del mask, _label_mask          # Sample treatment groups from suspect records.
        evidence = collect_evidence(dirty, fds, cfg, np.zeros(dirty.shape))
        if cfg.state_influence:
            # Compute the influence feature against the episode's held-out reference split.
            evidence.influence_score = influence_deficit(dirty[feature_columns], dirty[label_column],
                                                         reference[feature_columns],
                                                         reference[label_column], seed)
        unresolved = unresolved_structural(evidence, list(dirty.columns), fds)
        features = record_features(dirty, evidence, dirty[label_column], unresolved, cfg.state_influence)
        train_x, reference_x = ordinal_encode(dirty[feature_columns].astype(str),
                                              reference[feature_columns].astype(str))
        train_y = dirty[label_column].astype(str).to_numpy()
        reference_y = reference[label_column].astype(str).to_numpy()
        base = _probe_utility(train_x, train_y, np.ones(len(dirty)), reference_x, reference_y, adapter,
                              cfg.weighted_probe, cfg.probe_draws, seed)
        if not np.isfinite(base):
            continue
        gated = evidence.gate_passed & (evidence.candidate != None)          # noqa: E711
        repaired_x = None
        if gated.any():
            repaired = dirty.astype(object).copy()
            for r, c in zip(*np.where(gated)):
                repaired.iat[r, c] = evidence.candidate[r, c]
            repaired_x, _ = ordinal_encode(repaired[feature_columns].astype(str),
                                           reference[feature_columns].astype(str))
        eligible = np.flatnonzero(evidence.suspect.any(axis=1))
        if eligible.size < 8:
            continue
        for action in (Action.DELETE, Action.DOWNWEIGHT, Action.REPAIR):
            if action is Action.REPAIR and repaired_x is None:
                continue
            for _ in range(subsets_per_action):
                size = int(rng.integers(max(2, eligible.size // 6), max(3, eligible.size // 2) + 1))
                treated = rng.choice(eligible, size=min(size, eligible.size), replace=False)
                weight = np.ones(len(dirty))
                trial_x = train_x
                if action is Action.DELETE:
                    weight[treated] = 0.0
                elif action is Action.DOWNWEIGHT:
                    weight[treated] = cfg.min_weight
                else:
                    trial_x = train_x.copy()
                    trial_x[treated] = repaired_x[treated]
                trial = _probe_utility(trial_x, train_y, weight, reference_x, reference_y, adapter,
                                       cfg.weighted_probe, cfg.probe_draws, seed)
                if not np.isfinite(trial):
                    continue
                marginal = (trial - base) / float(treated.size)
                rows_x.append(features[treated])
                rows_y.append(np.full(treated.size, marginal))
                rows_a.append(np.full(treated.size, int(action)))

    assert rows_x, "the value estimator saw no usable episode"
    features_all = np.vstack(rows_x)
    targets_all = np.concatenate(rows_y)
    actions_all = np.concatenate(rows_a)
    models = []
    for action in range(N_ACTIONS):
        selected = actions_all == action
        model = LGBMRegressor(n_estimators=80, num_leaves=15, learning_rate=0.08, verbose=-1,
                              random_state=cfg.seed, min_child_samples=10)
        if selected.sum() >= 20:
            model.fit(features_all[selected], targets_all[selected])
        else:
            # Use retention as the zero-utility baseline.
            model.fit(features_all[:20], np.zeros(min(20, len(features_all))))
        models.append(model)
    return ActionValueModel(models=models)
