"""Calculate record and cell priors from prediction losses."""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=FutureWarning)
    import lightgbm as lgb

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold

from carveprep.config.config import PriorBackend
from carveprep.utils.numeric_canon import safe_to_numeric
from carveprep.utils.encoding import ordinal_encode
from carveprep.utils.normalize import clip_to_01

FMScorer = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

TABPFN_MAX_CLASSES = 10      # Use LightGBM for targets above the TabPFN class limit.
RESIDUAL_CLIP = 6.0          # squared standardized residual is clipped here and divided by it
N_ESTIMATORS = 30            # LightGBM trees per column-conditional model
_LOG_FLOOR = 1e-9


def _folds(n: int, k_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return fit and query indices, using all rows for both when ``k_folds`` is one."""
    if k_folds == 1:
        every = np.arange(n)
        return [(every, every)]
    assert 2 <= k_folds <= n, f"cross-fit needs k_folds == 1 or 2 <= k_folds <= n, got k_folds={k_folds}, n={n}"
    splitter = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
    return [(fit, query) for fit, query in splitter.split(np.arange(n))]


def _classify(backend: PriorBackend, X_fit: np.ndarray, y_fit: np.ndarray, X_query: np.ndarray,
              seed: int, fm_scorer: FMScorer | None) -> tuple[np.ndarray, np.ndarray]:
    """Fit a classifier and return query probabilities and class labels."""
    if backend is PriorBackend.TABPFN_V2:
        assert fm_scorer is not None, "TABPFN_V2 backend requires an fm_scorer callback"
        proba, classes = fm_scorer(X_fit, y_fit, X_query)
        return np.asarray(proba, dtype=float), np.asarray(classes)
    if backend is PriorBackend.LOGREG:
        model = LogisticRegression(max_iter=200, random_state=seed)
    else:
        model = lgb.LGBMClassifier(n_estimators=N_ESTIMATORS, num_leaves=15, learning_rate=0.1,
                                   min_child_samples=5, verbose=-1, random_state=seed)
    model.fit(X_fit, y_fit)
    return np.asarray(model.predict_proba(X_query), dtype=float), np.asarray(model.classes_)


def _regress(backend: PriorBackend, X_fit: np.ndarray, y_fit: np.ndarray, X_query: np.ndarray,
             seed: int) -> np.ndarray:
    """Fit the regressor and predict the query fold."""
    if backend is PriorBackend.LOGREG:
        model = LinearRegression()
    else:
        model = lgb.LGBMRegressor(n_estimators=N_ESTIMATORS, num_leaves=15, learning_rate=0.1,
                                  min_child_samples=5, verbose=-1, random_state=seed)
    model.fit(X_fit, y_fit)
    return np.asarray(model.predict(X_query), dtype=float)


def crossfit_nll(X: np.ndarray, y_codes: np.ndarray, n_classes: int, backend: PriorBackend,
                 k_folds: int, seed: int, fm_scorer: FMScorer | None = None) -> np.ndarray:
    """Held-out negative log-likelihood per record, divided by log(n_classes) and clipped to [0,1]."""
    nll = np.zeros(len(y_codes), dtype=float)
    for fit, query in _folds(len(y_codes), k_folds, seed):
        present = np.unique(y_codes[fit])
        if present.size == 1:
            # Assign unit probability to the sole observed class and the probability floor to other classes.
            p_true = np.where(y_codes[query] == present[0], 1.0, _LOG_FLOOR)
        else:
            proba, classes = _classify(backend, X[fit], y_codes[fit], X[query], seed, fm_scorer)
            position = {int(c): k for k, c in enumerate(classes)}
            p_true = np.array([proba[i, position[int(c)]] if int(c) in position else 0.0
                               for i, c in enumerate(y_codes[query])], dtype=float)
        nll[query] = -np.log(np.clip(p_true, _LOG_FLOOR, 1.0))
    return clip_to_01(nll / np.log(max(2, n_classes)))


def crossfit_residual(X: np.ndarray, y: np.ndarray, backend: PriorBackend, k_folds: int,
                      seed: int) -> np.ndarray:
    """Held-out squared standardized residual per record, clipped at 6 and divided by 6."""
    squared = np.zeros(len(y), dtype=float)
    for fit, query in _folds(len(y), k_folds, seed):
        squared[query] = (y[query] - _regress(backend, X[fit], y[fit], X[query], seed)) ** 2
    variance = max(float(np.var(y)), 1e-9)
    return np.clip(squared / variance, 0.0, RESIDUAL_CLIP) / RESIDUAL_CLIP


def cell_predictions(df: pd.DataFrame, backend: PriorBackend, k_folds: int, max_rows: int, seed: int,
                     fm_scorer: FMScorer | None = None,
                     columns: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fit categorical predictions and confidence scores for the requested columns."""
    n_all, d = df.shape
    predicted = np.full((n_all, d), "", dtype=object)
    confidence = np.zeros((n_all, d), dtype=float)
    if n_all == 0:
        return predicted, confidence
    targets = list(range(d)) if columns is None else sorted({int(j) for j in columns})
    work = df.head(max_rows).reset_index(drop=True) if n_all > max_rows else df.reset_index(drop=True)
    n = len(work)
    encoded = ordinal_encode(work.astype(str))[0]
    for j in targets:
        series = work[work.columns[j]]
        if _is_numeric_column(series):
            continue
        codes, uniques = pd.factorize(series.astype(str))
        if len(uniques) < 2:
            continue
        features = encoded[:, [k for k in range(d) if k != j]]
        column_backend = _column_backend(backend, len(uniques))
        for fit, query in _folds(n, k_folds, seed):
            present = np.unique(codes[fit])
            if present.size == 1:
                predicted[query, j] = uniques[int(present[0])]
                confidence[query, j] = 1.0
                continue
            proba, classes = _classify(column_backend, features[fit], codes[fit], features[query], seed, fm_scorer)
            best = np.argmax(proba, axis=1)
            predicted[query, j] = uniques[np.asarray(classes)[best].astype(int)]
            confidence[query, j] = proba[np.arange(len(query)), best]
    return predicted, confidence


def _is_numeric_column(series: pd.Series) -> bool:
    """Require at least max(10, floor(n/2)) numeric cells in a column of length n."""
    numeric = safe_to_numeric(series, errors="coerce")
    return int(numeric.notna().sum()) >= max(10, int(0.5 * len(series)))


def _column_backend(backend: PriorBackend, n_classes: int) -> PriorBackend:
    """Choose a compatible backend for the column's class count."""
    if backend is PriorBackend.TABPFN_V2 and n_classes > TABPFN_MAX_CLASSES:
        return PriorBackend.LIGHTGBM
    return backend


def _infer_task(y: np.ndarray | pd.Series) -> str:
    """Regression when the label is numeric with more than 20 distinct values, else classification."""
    series = pd.Series(y)
    numeric = safe_to_numeric(series, errors="coerce")
    if int(numeric.notna().sum()) == len(series) and int(numeric.nunique()) > 20:
        return "regression"
    return "classification"


def record_prior(X_df: pd.DataFrame, y: np.ndarray | pd.Series, backend: PriorBackend,
                 k_folds: int, seed: int, device: str, fm_scorer: FMScorer | None = None,
                 task: str | None = None) -> np.ndarray:
    """Compute a normalized label prediction loss for each record."""
    assert len(X_df) == len(y), f"features {len(X_df)} and label {len(y)} disagree on the record count"
    del device
    X = ordinal_encode(X_df.astype(str))[0]
    task = task or _infer_task(y)
    if task == "regression":
        values = safe_to_numeric(pd.Series(y), errors="coerce")
        assert values.notna().all(), "a regression label must parse as numeric for every record"
        return crossfit_residual(X, values.to_numpy(dtype=float), backend, k_folds, seed)
    codes, uniques = pd.factorize(pd.Series(y).astype(str))
    assert len(uniques) >= 2, "a classification label must take at least two values"
    return crossfit_nll(X, codes, len(uniques), _column_backend(backend, len(uniques)),
                        k_folds, seed, fm_scorer)


def reference_record_prior(X_df: pd.DataFrame, y: np.ndarray | pd.Series, reference_X: pd.DataFrame,
                           reference_y: np.ndarray | pd.Series, backend: PriorBackend,
                           seed: int, device: str, fm_scorer: FMScorer | None = None,
                           task: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized losses and label diagnostics from a model fitted on the reference frame."""
    assert len(X_df) == len(y), f"features {len(X_df)} and label {len(y)} disagree on the record count"
    assert len(reference_X) == len(reference_y), "reference features and labels disagree on the record count"
    del device
    task = task or _infer_task(y)
    X_all, X_ref = ordinal_encode(X_df.astype(str), reference_X.astype(str))
    if task == "regression":
        values = safe_to_numeric(pd.Series(y), errors="coerce")
        ref_values = safe_to_numeric(pd.Series(reference_y), errors="coerce")
        assert values.notna().all(), "a regression label must parse as numeric for every record"
        assert ref_values.notna().all(), "a regression reference label must parse as numeric for every record"
        residual = _clean_residual(X_all, values.to_numpy(dtype=float), X_ref,
                                   ref_values.to_numpy(dtype=float), backend, seed)
        return residual, residual
    codes, uniques = pd.factorize(pd.concat([pd.Series(y).astype(str), pd.Series(reference_y).astype(str)],
                                            ignore_index=True))
    assert len(uniques) >= 2, "a classification label must take at least two values"
    train_codes, ref_codes = codes[:len(y)], codes[len(y):]
    # Fit the conditional model on the reference frame.
    scoring_backend = _column_backend(PriorBackend.TABPFN_V2 if fm_scorer is not None else backend,
                                      len(uniques))
    probability = _clean_label_probability(X_all, train_codes, X_ref, ref_codes, scoring_backend,
                                           seed, fm_scorer)
    return _normalised_nll(probability, len(uniques)), probability


def _clean_label_probability(X: np.ndarray, codes: np.ndarray, X_ref: np.ndarray, ref_codes: np.ndarray,
                             backend: PriorBackend, seed: int,
                             fm_scorer: FMScorer | None) -> np.ndarray:
    """Probability a model fitted on the reference frame assigns to each record's own label."""
    present = np.unique(ref_codes)
    if present.size == 1:
        return np.where(codes == present[0], 1.0, _LOG_FLOOR)
    proba, classes = _classify(backend, X_ref, ref_codes, X, seed, fm_scorer)
    position = {int(c): k for k, c in enumerate(classes)}
    return np.array([proba[i, position[int(c)]] if int(c) in position else 0.0
                     for i, c in enumerate(codes)], dtype=float)


def _normalised_nll(probability: np.ndarray, n_classes: int) -> np.ndarray:
    """Negative log of the own-label probability, divided by log(n_classes) and clipped to [0,1]."""
    return clip_to_01(-np.log(np.clip(probability, _LOG_FLOOR, 1.0)) / np.log(max(2, n_classes)))


def _clean_nll(X: np.ndarray, codes: np.ndarray, X_ref: np.ndarray, ref_codes: np.ndarray,
               n_classes: int, backend: PriorBackend, seed: int,
               fm_scorer: FMScorer | None) -> np.ndarray:
    """Normalised negative log-likelihood of each record's label under a model fitted on the reference."""
    return _normalised_nll(_clean_label_probability(X, codes, X_ref, ref_codes, backend, seed, fm_scorer),
                           n_classes)


def _clean_residual(X: np.ndarray, values: np.ndarray, X_ref: np.ndarray, ref_values: np.ndarray,
                    backend: PriorBackend, seed: int) -> np.ndarray:
    """Standardised squared residual of each record under a regressor fitted on the reference."""
    predicted = _regress(backend, X_ref, ref_values, X, seed)
    variance = max(float(np.var(ref_values)), 1e-9)
    return np.clip((values - predicted) ** 2 / variance, 0.0, RESIDUAL_CLIP) / RESIDUAL_CLIP


def prior_score(df: pd.DataFrame, backend: PriorBackend, k_folds: int, max_rows: int, seed: int,
                device: str, fm_scorer: FMScorer | None = None,
                columns: list[int] | None = None) -> np.ndarray:
    """Predict each requested column from the others and normalize its cell losses."""
    del device
    n_all, d = df.shape
    if n_all == 0:
        return np.zeros((0, d), dtype=float)
    targets = list(range(d)) if columns is None else sorted({int(j) for j in columns})
    assert all(0 <= j < d for j in targets), f"column indices {targets} fall outside a table of width {d}"
    work = df.head(max_rows).reset_index(drop=True) if n_all > max_rows else df.reset_index(drop=True)
    n = len(work)
    score = np.zeros((n, d), dtype=float)
    encoded = ordinal_encode(work.astype(str))[0]

    for j in targets:
        col = work.columns[j]
        features = encoded[:, [k for k in range(d) if k != j]]
        series = work[col]
        if _is_numeric_column(series):
            numeric = safe_to_numeric(series, errors="coerce")
            values = numeric.fillna(numeric.median()).to_numpy(dtype=float)
            column = crossfit_residual(features, values, _column_backend(backend, 0), k_folds, seed)
            # Set a loss floor of 0.95 for unparseable values in a numeric column.
            column[numeric.isna().to_numpy()] = np.maximum(column[numeric.isna().to_numpy()], 0.95)
        else:
            codes, uniques = pd.factorize(series.astype(str))
            if len(uniques) < 2:
                continue
            column = crossfit_nll(features, codes, len(uniques), _column_backend(backend, len(uniques)),
                                  k_folds, seed, fm_scorer)
        score[:, j] = column

    if n_all > n:
        full = np.zeros((n_all, d), dtype=float)
        full[:n] = score
        full[n:] = score.mean(axis=0)
        return full
    return score
