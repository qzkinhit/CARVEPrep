"""Define the model interface used for preparation and evaluation."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.utils.contracts import TrainingSet


@runtime_checkable
class FoundationModelAdapter(Protocol):
    """Interface for in-context prediction, cell scoring and post-training."""

    def fit_icl(self, X: pd.DataFrame, y: np.ndarray) -> "FoundationModelAdapter":
        """Load the support set for in-context prediction."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities of the query frame under the loaded support set."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Hard predictions of the query frame under the loaded support set."""

    def finetune(self, train: TrainingSet, cfg: CARVEPrepConfig,
                 reference: tuple[pd.DataFrame, np.ndarray] | None = None):
        """Post-train on a weighted training set and return the fitted model and run statistics."""

    def per_cell_scorer(self, X_fit: np.ndarray, y_fit: np.ndarray,
                        X_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Column-conditional scorer callback: returns ``(proba, classes)`` for the query rows."""
