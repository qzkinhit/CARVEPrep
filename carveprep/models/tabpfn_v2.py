"""Adapt TabPFN-v2 for in-context scoring and post-training."""
from __future__ import annotations

from carveprep.utils.numeric_canon import safe_to_numeric

import numpy as np
import pandas as pd
from tabpfn import TabPFNClassifier, TabPFNRegressor

import carveprep.models.tabpfn_compat  # noqa: F401  installs the ARPACK fallback before any fit

from carveprep.config import CARVEPrepConfig
from carveprep.training.finetune_data import MAX_CLASSES, class_codes, shared_feature_matrices
from carveprep.utils.contracts import TrainingSet


def as_frame(X) -> pd.DataFrame:
    """Wrap arrays in DataFrames with positional column names."""
    if isinstance(X, pd.DataFrame):
        return X
    matrix = np.asarray(X)
    assert matrix.ndim == 2, f"expected a 2d feature matrix, got shape {matrix.shape}"
    return pd.DataFrame(matrix, columns=[f"f{j}" for j in range(matrix.shape[1])])


def supports_target(y: np.ndarray) -> bool:
    """Check the target against the TabPFN-v2 class limit."""
    return int(pd.Series(np.asarray(y).reshape(-1)).nunique()) <= MAX_CLASSES


class TabPFNv2Adapter:
    """Foundation-model adapter over tabpfn 2.2.1 (implements ``models.base.FoundationModelAdapter``)."""

    MAX_CLASSES = MAX_CLASSES

    def __init__(self, device: str = "cpu", n_estimators: int = 1,
                 task_type: str = "classification") -> None:
        assert task_type in ("classification", "regression"), f"unknown task_type {task_type!r}"
        self.device = device
        self.n_estimators = int(n_estimators)
        self.task_type = task_type
        self.classes_: np.ndarray | None = None
        self._support_X: pd.DataFrame | None = None
        self._support_y: np.ndarray | None = None

    def _estimator(self):
        """A fresh in-context model with the adapter's device and ensemble size."""
        if self.task_type == "regression":
            return TabPFNRegressor(device=self.device, n_estimators=self.n_estimators,
                                   ignore_pretraining_limits=True)
        return TabPFNClassifier(device=self.device, n_estimators=self.n_estimators,
                                ignore_pretraining_limits=True)

    def fit_icl(self, X, y) -> "TabPFNv2Adapter":
        """Store the support set for fitting when the query data arrive."""
        self._support_X = as_frame(X)
        self._support_y = np.asarray(y).reshape(-1)
        assert len(self._support_X) == self._support_y.size, "support X and y disagree on length"
        return self

    def _fit_on_support(self, X_query):
        """Encode support and query together, fit the in-context model, return (model, X_query)."""
        assert self._support_X is not None, "call fit_icl before predicting"
        support, query = shared_feature_matrices(self._support_X, as_frame(X_query))
        model = self._estimator()
        if self.task_type == "regression":
            self.classes_ = None
            model.fit(support, safe_to_numeric(pd.Series(self._support_y)).to_numpy(dtype=float))
            return model, query
        (codes,), classes = class_codes(self._support_y)
        self.classes_ = classes
        model.fit(support, codes)
        return model, query

    def predict(self, X) -> np.ndarray:
        """Predictions on the query frame, mapped back to the support set's own labels."""
        model, query = self._fit_on_support(X)
        prediction = model.predict(query)
        return prediction if self.classes_ is None else self.classes_[prediction.astype(int)]

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities on the query frame, columns ordered like ``classes_``."""
        assert self.task_type == "classification", "predict_proba is classification only"
        model, query = self._fit_on_support(X)
        return model.predict_proba(query)

    def column_scorer(self, X_fit, y_fit, X_query) -> tuple[np.ndarray, np.ndarray]:
        """Column-conditional cell scorer for ``prior_score``: returns (proba, classes)."""
        y = np.asarray(y_fit).reshape(-1)
        n_classes = int(pd.Series(y).nunique())
        if n_classes > MAX_CLASSES:
            raise ValueError(f"column has {n_classes} classes, above the TabPFN-v2 limit of "
                             f"{MAX_CLASSES}; the caller must route this column to another backend")
        adapter = TabPFNv2Adapter(self.device, self.n_estimators, "classification")
        adapter.fit_icl(X_fit, y)
        return adapter.predict_proba(X_query), adapter.classes_

    def record_scorer(self, X_fit, y_fit, X_query) -> tuple[np.ndarray, np.ndarray]:
        """Label-conditional record scorer for ``record_prior``: same contract as ``column_scorer``."""
        return self.column_scorer(X_fit, y_fit, X_query)

    def per_cell_scorer(self, X_fit, y_fit, X_query) -> tuple[np.ndarray, np.ndarray]:
        """Protocol name of ``column_scorer`` (``models.base.FoundationModelAdapter``)."""
        return self.column_scorer(X_fit, y_fit, X_query)

    def finetune(self, train: TrainingSet, cfg: CARVEPrepConfig,
                 reference: tuple[pd.DataFrame, np.ndarray] | None = None,
                 lora: bool = False, seed: int = 0):
        """Post-train on the weighted training set (delegates to ``training.finetune_loop``)."""
        from carveprep.training.finetune_loop import finetune_tabpfn

        if self.task_type == "regression":
            raise NotImplementedError(
                "weighted fine-tuning expects a classification task")
        return finetune_tabpfn(train, cfg, reference=reference, lora=lora, seed=seed)
