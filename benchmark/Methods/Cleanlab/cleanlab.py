"""Estimate label probabilities and rank records by self-confidence."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import OrdinalEncoder

try:
    import cleanlab as _cleanlab
    from cleanlab.filter import find_label_issues
    HAS_CLEANLAB = True
except ImportError:
    _cleanlab = None
    find_label_issues = None
    HAS_CLEANLAB = False

NAME = "Cleanlab"
RARE_CLASS_MIN = 5      # Minimum class size before merging rare classes for cross-validation.
PROBE_CV = 5
VERSION = getattr(_cleanlab, "__version__", "not installed")


def probe_predicted_probabilities(dirty: pd.DataFrame, label_column: str,
                                  feature_columns: list[str]
                                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Estimate class probabilities with a logistic probe."""
    raw = dirty[label_column].astype(str)
    counts = raw.value_counts()
    rare = set(counts[counts < RARE_CLASS_MIN].index)
    merged = raw.where(~raw.isin(rare), other="__RARE__")
    n_rare = int(raw.isin(rare).sum())
    remaining = merged.value_counts()
    if "__RARE__" in remaining.index and remaining["__RARE__"] < RARE_CLASS_MIN:
        merged = merged.where(merged != "__RARE__", other=remaining.idxmax())
    labels, _ = pd.factorize(merged, sort=True)
    folds = max(2, int(min(PROBE_CV, pd.Series(labels).value_counts().min())))
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    features = np.nan_to_num(encoder.fit_transform(dirty[feature_columns].astype(str)), nan=-1.0)
    proba = cross_val_predict(LogisticRegression(max_iter=300), features, labels,
                              cv=folds, method="predict_proba")
    return labels, proba, features, n_rare, folds


def label_issues(dirty: pd.DataFrame, label_column: str,
                 feature_columns: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Confident-learning label issues: (sample_weight, flagged cells, issue counts)."""
    assert HAS_CLEANLAB, "the official operating point needs the package: pip install 'cleanlab>=2.6'"
    labels, proba, _features, n_rare, folds = probe_predicted_probabilities(
        dirty, label_column, feature_columns)
    issues = np.asarray(find_label_issues(labels=labels, pred_probs=proba, n_jobs=1), dtype=bool)
    flagged = np.zeros(dirty.shape, dtype=bool)
    flagged[issues, dirty.columns.get_loc(label_column)] = True
    return np.where(issues, 0.0, 1.0), flagged, {
        "n_label_issues": int(issues.sum()), "n_outlier_issues": 0, "n_near_duplicate_issues": 0,
        "n_rare_merged": n_rare, "probe_cv": folds, "cleanlab_version": VERSION}


def self_confidence(proba: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return the predicted probability of each recorded label."""
    return np.asarray(proba)[np.arange(len(labels)), np.asarray(labels, dtype=int)]


def confident_learning_weights(dirty: pd.DataFrame, label_column: str, feature_columns: list[str],
                               budget: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Assign zero weight to the lowest-ranked records up to the pruning budget."""
    labels, proba, _features, n_rare, folds = probe_predicted_probabilities(
        dirty, label_column, feature_columns)
    confidence = self_confidence(proba, labels)
    order = np.argsort(confidence, kind="stable")
    budget = int(np.clip(budget, 0, len(labels)))
    if HAS_CLEANLAB:
        ranked = np.asarray(find_label_issues(labels=labels, pred_probs=proba, n_jobs=1,
                                              return_indices_ranked_by="self_confidence"), dtype=int)
        source = "cleanlab.filter.find_label_issues"
    else:
        ranked = np.empty(0, dtype=int)
        source = "closed-form self-confidence ranking"
    pruned = list(ranked[:budget])
    chosen = set(int(i) for i in pruned)
    for index in order:
        if len(pruned) >= budget:
            break
        if int(index) not in chosen:
            pruned.append(int(index))
            chosen.add(int(index))
    issues = np.zeros(len(labels), dtype=bool)
    issues[np.asarray(sorted(chosen), dtype=int)] = True
    flagged = np.zeros(dirty.shape, dtype=bool)
    flagged[issues, dirty.columns.get_loc(label_column)] = True
    return np.where(issues, 0.0, 1.0), flagged, {
        "n_label_issues": int(issues.sum()), "n_filter_flagged": int(len(ranked)),
        "n_rare_merged": n_rare, "probe_cv": folds, "ranking_source": source,
        "cleanlab_version": VERSION}


def datalab_issues(dirty: pd.DataFrame, label_column: str,
                   feature_columns: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Datalab audit over label, outlier and near-duplicate issue types."""
    assert HAS_CLEANLAB, "the Datalab audit needs the package: pip install 'cleanlab>=2.6'"
    from cleanlab import Datalab

    labels, proba, features, n_rare, folds = probe_predicted_probabilities(
        dirty, label_column, feature_columns)
    deviation = features.std(axis=0)
    deviation[deviation == 0] = 1.0
    standardized = (features - features.mean(axis=0)) / deviation
    lab = Datalab(data=pd.DataFrame({"__label__": labels}), label_name="__label__",
                  task="classification")
    lab.find_issues(features=standardized, pred_probs=proba,
                    issue_types={"label": {}, "outlier": {}, "near_duplicate": {}})
    found = lab.get_issues()
    is_label = np.asarray(found.get("is_label_issue", pd.Series(False, index=found.index)), dtype=bool)
    is_outlier = np.asarray(found.get("is_outlier_issue", pd.Series(False, index=found.index)), dtype=bool)
    is_duplicate = np.asarray(found.get("is_near_duplicate_issue", pd.Series(False, index=found.index)), dtype=bool)
    flagged = np.zeros(dirty.shape, dtype=bool)
    flagged[is_label, dirty.columns.get_loc(label_column)] = True
    for column in feature_columns:
        flagged[is_outlier, dirty.columns.get_loc(column)] = True
    return np.where(is_label | is_outlier, 0.0, 1.0), flagged, {
        "n_label_issues": int(is_label.sum()), "n_outlier_issues": int(is_outlier.sum()),
        "n_near_duplicate_issues": int(is_duplicate.sum()),
        "n_rare_merged": n_rare, "probe_cv": folds, "cleanlab_version": VERSION}
