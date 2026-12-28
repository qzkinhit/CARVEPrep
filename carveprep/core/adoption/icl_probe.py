"""Score each candidate on the reference records in context or after post-training."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.inference.support_replay import expand_support, support_replay_plan, weighted_inclusion_draws
from carveprep.utils.contracts import TrainingSet
from carveprep.utils.encoding import ordinal_encode

MIN_PROBE_RECORDS = 2
# Reserve enough records for the context and query split.
MIN_FINETUNE_RECORDS = 12


def _surviving(train_df: pd.DataFrame, weights: np.ndarray | None, label: str,
               feats: list[str] | None,
               min_survivor_fraction: float = 0.2,
               trace: dict | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray] | None:
    """Return the retained features, labels and weights if the table can be scored."""
    features = [f for f in (feats or list(train_df.columns)) if f in train_df.columns and f != label]
    if not features or label not in train_df.columns:
        if trace is not None:
            trace["reason"] = "missing_features_or_label"
        return None
    weight = np.ones(len(train_df)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    keep = np.flatnonzero(weight > 0.0)
    if keep.size < max(MIN_PROBE_RECORDS, int(np.ceil(min_survivor_fraction * len(train_df)))):
        if trace is not None:
            trace["reason"] = "too_few_surviving_records"
        return None
    labels = train_df[label].astype(str).to_numpy()[keep]
    if np.unique(labels).size < 2:
        if trace is not None:
            trace["reason"] = "single_surviving_class"
        return None
    survivors = train_df.iloc[keep][features]
    # Skip candidates with constant features after deletion.
    if not any(survivors[column].astype(str).nunique() > 1 for column in features):
        if trace is not None:
            trace["reason"] = "constant_surviving_features"
        return None
    return survivors, labels, weight[keep]


def _scores_with_tiebreak(adapter, query, truth: np.ndarray) -> np.ndarray:
    """Return a binary correctness score for each query."""
    try:
        proba = np.asarray(adapter.predict_proba(query), dtype=float)
    except (AssertionError, ValueError, RuntimeError, AttributeError):
        predicted = np.asarray(adapter.predict(query)).astype(str)
        return (predicted == truth).astype(float)
    # predict_proba fits lazily and refreshes the current support class vocabulary.
    classes = getattr(adapter, "classes_", None)
    names = np.asarray(classes).astype(str) if classes is not None \
        else np.arange(proba.shape[1]).astype(str)
    predicted = names[proba.argmax(axis=1)]
    correct = (predicted == truth).astype(float)
    return correct


def icl_rowscores(adapter, train_df: pd.DataFrame, weights: np.ndarray | None,
                  reference_df: pd.DataFrame, label: str,
                  feats: list[str] | None = None,
                  min_survivor_fraction: float = 0.2,
                  trace: dict | None = None, weighted: bool = False, draws: int = 3,
                  seed: int = 0) -> np.ndarray | None:
    """Score the reference records with the candidate as the in-context support set."""
    survivors = _surviving(train_df, weights, label, feats, min_survivor_fraction, trace)
    if survivors is None:
        return None
    if label not in reference_df.columns:
        if trace is not None:
            trace["reason"] = "missing_reference_label"
        return None
    support_df, support_y, support_w = survivors
    features = list(support_df.columns)
    if any(f not in reference_df.columns for f in features):
        if trace is not None:
            trace["reason"] = "missing_reference_features"
        return None
    support_enc, reference_enc = ordinal_encode(support_df.astype(str),
                                                reference_df[features].astype(str))
    truth = reference_df[label].astype(str).to_numpy()
    if weighted and np.any(support_w < 1.0):
        scores = []
        # Cap base probabilities at one before filling each class.
        for positions in weighted_inclusion_draws(np.minimum(support_w, 1.0), support_y, draws, seed):
            if positions.size < MIN_PROBE_RECORDS or np.unique(support_y[positions]).size < 2:
                continue
            adapter.fit_icl(support_enc[positions], support_y[positions])
            scores.append(_scores_with_tiebreak(adapter, reference_enc, truth))
        if not scores:
            if trace is not None:
                trace["reason"] = "insufficient_sampled_support"
            return None
        if trace is not None:
            trace["draws"] = len(scores)
        return np.mean(np.vstack(scores), axis=0)
    counts = support_replay_plan(support_w)
    support_X, replayed_y = expand_support(pd.DataFrame(support_enc, columns=features), support_y, counts)
    if len(support_X) < MIN_PROBE_RECORDS or np.unique(replayed_y).size < 2:
        if trace is not None:
            trace["reason"] = "insufficient_replayed_support"
        return None
    adapter.fit_icl(support_X.to_numpy(), replayed_y)
    return _scores_with_tiebreak(adapter, reference_enc, truth)


def finetune_rowscores(cfg: CARVEPrepConfig, train_df: pd.DataFrame, weights: np.ndarray | None,
                       reference_df: pd.DataFrame, label: str,
                       feats: list[str] | None = None,
                       init_state: dict | None = None, runs: int | None = None,
                       first_run: int = 0, trace: dict | None = None) -> np.ndarray | None:
    """Compute per-record reference scores after training on the candidate table."""
    from carveprep.training.finetune_loop import finetune_tabpfn, icl_rowscores as finetuned_rowscores

    survivors = _surviving(train_df, weights, label, feats, cfg.min_survivor_fraction, trace)
    if survivors is None:
        return None
    if label not in reference_df.columns:
        if trace is not None:
            trace["reason"] = "missing_reference_label"
        return None
    support_df, support_y, support_w = survivors
    features = list(support_df.columns)
    if any(f not in reference_df.columns for f in features):
        if trace is not None:
            trace["reason"] = "missing_reference_features"
        return None
    support_enc, reference_enc = ordinal_encode(support_df.astype(str),
                                                reference_df[features].astype(str))
    if len(support_df) < MIN_FINETUNE_RECORDS:
        if trace is not None:
            trace["reason"] = "too_few_finetune_records"
        return None
    support_frame = pd.DataFrame(support_enc, columns=features)
    reference_frame = pd.DataFrame(reference_enc, columns=features)
    varying = [c for c in features if support_frame[c].nunique() > 1]
    if not varying:
        if trace is not None:
            trace["reason"] = "constant_encoded_features"
        return None
    training = TrainingSet(X=support_frame, y=support_y, sample_weight=support_w,
                           kept_index=np.arange(len(support_frame)))
    probe_cfg = cfg.with_updates(early_stop_patience=0, context_sampling=cfg.probe_context_sampling)
    truth = reference_df[label].astype(str).to_numpy()
    n_runs = max(1, int(cfg.probe_seeds)) if runs is None else int(runs)
    scores = [finetuned_rowscores(finetune_tabpfn(training, probe_cfg, None, False,
                                                  cfg.seed + 101 * (first_run + repeat),
                                                  init_state=init_state),
                                  support_frame, support_y, reference_frame, truth)
              for repeat in range(n_runs)]
    if trace is not None:
        trace["runs"] = [rows.copy() for rows in scores]
        trace["seeds"] = [cfg.seed + 101 * (first_run + repeat) for repeat in range(n_runs)]
        trace["context_sampling"] = probe_cfg.context_sampling
    return np.mean(np.vstack(scores), axis=0)
