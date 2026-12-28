"""Score records and columns with an in-context TabICL classifier."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.training.finetune_data import MAX_CLASSES, class_codes, shared_feature_matrices
from carveprep.models.tabpfn_v2 import as_frame

_MODEL_CACHE: dict = {}


def _classifier_cls():
    from tabicl import TabICLClassifier

    class CachedTabICLClassifier(TabICLClassifier):
        """TabICLClassifier whose checkpoint is loaded once per process."""

        def _load_model(self) -> None:  # noqa: D401
            key = (self.checkpoint_version, str(self.model_path))
            if key not in _MODEL_CACHE:
                super()._load_model()
                _MODEL_CACHE[key] = (self.model_, self.model_config_, self.model_path_)
            self.model_, self.model_config_, self.model_path_ = _MODEL_CACHE[key]

    return CachedTabICLClassifier


class TabICLAdapter:
    """Provide in-context predictions with TabICL."""

    MAX_CLASSES = MAX_CLASSES

    def __init__(self, device: str = "cpu", n_estimators: int = 8, task_type: str = "classification",
                 random_state: int = 0) -> None:
        assert task_type == "classification", "the TabICL adapter is classification only"
        self.device = device
        self.n_estimators = int(n_estimators)
        self.task_type = task_type
        self.random_state = int(random_state)
        self.classes_: np.ndarray | None = None
        self._support_X: pd.DataFrame | None = None
        self._support_y: np.ndarray | None = None

    def _estimator(self):
        return _classifier_cls()(n_estimators=self.n_estimators, device=self.device,
                                 random_state=self.random_state, verbose=False)

    def fit_icl(self, X, y) -> "TabICLAdapter":
        self._support_X = as_frame(X)
        self._support_y = np.asarray(y).reshape(-1)
        assert len(self._support_X) == self._support_y.size, "support X and y disagree on length"
        return self

    def _fit_on_support(self, X_query):
        assert self._support_X is not None, "call fit_icl before predicting"
        support, query = shared_feature_matrices(self._support_X, as_frame(X_query))
        (codes,), classes = class_codes(self._support_y)
        self.classes_ = classes
        model = self._estimator()
        if np.unique(codes).size < 2:
            return None, query
        model.fit(support, codes)
        return model, query

    def predict_proba(self, X) -> np.ndarray:
        model, query = self._fit_on_support(X)
        n_classes = len(self.classes_)
        if model is None:                         # Return the sole support class.
            return np.ones((len(query), 1), dtype=float)
        proba = np.asarray(model.predict_proba(query), dtype=float)
        # Align probability columns with the support label codes.
        out = np.zeros((len(query), n_classes), dtype=float)
        out[:, np.asarray(model.classes_).astype(int)] = proba
        return out

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return np.asarray(self.classes_)[proba.argmax(axis=1)]

    def column_scorer(self, X_fit, y_fit, X_query) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y_fit).reshape(-1)
        n_classes = int(pd.Series(y).nunique())
        if n_classes > MAX_CLASSES:
            raise ValueError(f"column has {n_classes} classes, above the adapter limit of {MAX_CLASSES}, "
                             "the caller must route this column to another backend")
        adapter = TabICLAdapter(self.device, self.n_estimators, "classification", self.random_state)
        adapter.fit_icl(X_fit, y)
        return adapter.predict_proba(X_query), adapter.classes_

    def record_scorer(self, X_fit, y_fit, X_query):
        return self.column_scorer(X_fit, y_fit, X_query)

    def per_cell_scorer(self, X_fit, y_fit, X_query):
        return self.column_scorer(X_fit, y_fit, X_query)

    def finetune(self, *args, **kwargs):
        raise NotImplementedError("the TabICL adapter is an in-context consumer only")
