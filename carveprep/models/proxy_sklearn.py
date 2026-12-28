"""Score records and columns with LightGBM or logistic regression on CPU."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from carveprep.models.tabpfn_v2 import as_frame
from carveprep.training.finetune_data import shared_feature_matrices
from carveprep.utils.metrics import paired_rowscores


def probe_rowscores(train_df: pd.DataFrame, weights: np.ndarray | None,
                    reference_df: pd.DataFrame, label: str, task: str,
                    feats: list[str] | None = None) -> np.ndarray | None:
    """Per-record probe scores of a candidate table on the reference frame (adoption probe)."""
    return paired_rowscores(train_df, weights, reference_df, label, task, feats)


def _fit_query(X_fit, y_fit, X_query) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared encoding of the fit and query frames plus the string form of the target."""
    fit_matrix, query_matrix = shared_feature_matrices(as_frame(X_fit), as_frame(X_query))
    target = pd.Series(np.asarray(y_fit).reshape(-1)).astype(str).to_numpy()
    assert len(np.unique(target)) >= 2, "a column scorer needs at least two observed values"
    return fit_matrix, query_matrix, target


def lgbm_column_scorer(X_fit, y_fit, X_query) -> tuple[np.ndarray, np.ndarray]:
    """Gradient-boosted column-conditional scorer (30 trees, the cross-fit prior default on CPU)."""
    fit_matrix, query_matrix, target = _fit_query(X_fit, y_fit, X_query)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LGBMClassifier(n_estimators=30, verbose=-1, random_state=0)
        model.fit(fit_matrix, target)
        return model.predict_proba(query_matrix), np.asarray(model.classes_)


def logreg_column_scorer(X_fit, y_fit, X_query) -> tuple[np.ndarray, np.ndarray]:
    """Estimate column-conditional probabilities with logistic regression."""
    fit_matrix, query_matrix, target = _fit_query(X_fit, y_fit, X_query)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(max_iter=200)
        model.fit(fit_matrix, target)
        return model.predict_proba(query_matrix), np.asarray(model.classes_)
