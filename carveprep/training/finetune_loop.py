"""Post-train TabPFN-v2 with weighted query loss and optional reference-based early stopping."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier
from tabpfn.finetune_utils import clone_model_for_evaluation
from tabpfn.utils import meta_dataset_collator
from torch.utils.data import DataLoader

import carveprep.models.tabpfn_compat  # noqa: F401  installs the ARPACK fallback before any fit

from carveprep.config import CARVEPrepConfig
from carveprep.training.finetune_data import RecordingSplitter, class_codes, shared_feature_matrices
from carveprep.training.lora_adapter import is_lora_wrapped, merged_evaluation_module, wrap_lora
from carveprep.training.weighted_loss import weighted_query_loss
from carveprep.utils.contracts import TrainingSet
from carveprep.utils.logger import get_logger

_LOG = get_logger(__name__)


@dataclass
class FinetuneOutcome:
    """Model, training losses and run statistics from one fine-tuning run."""
    model: TabPFNClassifier
    eval_model_factory: Callable[[], TabPFNClassifier]
    train_losses: list[float]
    ref_acc_curve: list[float]
    wall_seconds: float
    n_params_trained: int
    best_epoch: int


def evaluation_clone(classifier: TabPFNClassifier, cfg: CARVEPrepConfig) -> TabPFNClassifier:
    """Deep-copy the fine-tuned weights into a fresh sklearn-style classifier for inference."""
    eval_args = {"device": cfg.device, "n_estimators": cfg.finetune_n_estimators,
                 "ignore_pretraining_limits": True}
    module = classifier.model_
    if not is_lora_wrapped(module):
        return clone_model_for_evaluation(classifier, eval_args, TabPFNClassifier)
    classifier.model_ = merged_evaluation_module(module)
    clone = clone_model_for_evaluation(classifier, eval_args, TabPFNClassifier)
    classifier.model_ = module
    return clone


def _icl_accuracy(clone: TabPFNClassifier, X_support: np.ndarray, y_support: np.ndarray,
                  X_query: np.ndarray, y_query: np.ndarray) -> float:
    """Fit the clone on the weighted training pool as in-context support and score the query."""
    clone.fit(X_support, y_support)
    return float((clone.predict(X_query) == y_query).mean())


def finetune_tabpfn(train: TrainingSet, cfg: CARVEPrepConfig,
                    reference: tuple[pd.DataFrame, np.ndarray] | None = None,
                    lora: bool = False, seed: int = 0,
                    init_state: dict | None = None, keep_initial: bool = False) -> FinetuneOutcome:
    """Train on weighted records and use the supplied reference data for early stopping."""
    weight = np.asarray(train.sample_weight, dtype=float).reshape(-1)
    assert weight.size == len(train.X), f"weights {weight.size} != rows {len(train.X)}"
    assert weight.min() > 0.0, "the training set must not contain deleted records (w == 0)"
    frames = [train.X] if reference is None else [train.X, reference[0]]
    labels = [train.y] if reference is None else [train.y, np.asarray(reference[1])]
    matrices = shared_feature_matrices(*frames)
    codes, _classes = class_codes(*labels)
    X_enc, y_codes = matrices[0], codes[0]
    assert len(np.unique(y_codes)) > 1, "fine-tuning needs at least two classes in the training set"

    classifier = TabPFNClassifier(device=cfg.device, n_estimators=cfg.finetune_n_estimators,
                                  random_state=seed, inference_precision=torch.float32,
                                  fit_mode="batched", differentiable_input=False,
                                  ignore_pretraining_limits=True)
    splitter = RecordingSplitter(cfg.finetune_query_fraction,
                                 weights=weight if cfg.context_sampling else None, seed=seed)
    dataset = classifier.get_preprocessed_datasets(X_enc, y_codes, splitter, max_data_size=None)
    loader = DataLoader(dataset, batch_size=1, collate_fn=meta_dataset_collator)
    if init_state is not None:
        classifier.model_.load_state_dict(init_state)
    if lora:
        wrap_lora(classifier, cfg)
    trainable = [p for p in classifier.model_.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=cfg.finetune_lr)
    n_params_trained = int(sum(p.numel() for p in trainable))

    train_losses: list[float] = []
    ref_acc_curve: list[float] = []
    best_state = copy.deepcopy(classifier.model_.state_dict())
    best_acc, best_epoch, stale = -np.inf, 0, 0
    started = time.time()
    initial_acc, initial_state = -np.inf, None
    if reference is not None and keep_initial:
        initial_acc = _icl_accuracy(evaluation_clone(classifier, cfg), X_enc, y_codes, matrices[1], codes[1])
        initial_state = best_state
        ref_acc_curve.append(initial_acc)
    for epoch in range(cfg.finetune_epochs):
        for _step in range(cfg.finetune_steps_per_epoch):
            for batch in loader:
                X_ctx, X_q, y_ctx, y_q, cat_ix, confs = batch
                _context_index, query_index = splitter.last
                classifier.fit_from_preprocessed(X_ctx, y_ctx, cat_ix, confs)
                logits = classifier.forward(X_q, return_logits=True)
                loss = weighted_query_loss(logits, y_q, torch.as_tensor(weight[query_index]))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach()))
        if reference is None:
            best_epoch = epoch
            best_state = copy.deepcopy(classifier.model_.state_dict())
            continue
        accuracy = _icl_accuracy(evaluation_clone(classifier, cfg), X_enc, y_codes,
                                 matrices[1], codes[1])
        ref_acc_curve.append(accuracy)
        _LOG.info("epoch %d loss %.4f reference accuracy %.4f", epoch, train_losses[-1], accuracy)
        if accuracy > best_acc:
            best_acc, best_epoch, stale = accuracy, epoch, 0
            best_state = copy.deepcopy(classifier.model_.state_dict())
        else:
            stale += 1
            if stale >= cfg.early_stop_patience:
                _LOG.info("early stop at epoch %d, best epoch %d (%.4f)", epoch, best_epoch, best_acc)
                break
    if initial_state is not None and initial_acc >= best_acc:
        _LOG.info("no epoch beat the starting weights (%.4f vs %.4f); returning them", initial_acc, best_acc)
        best_state, best_epoch = initial_state, -1
    classifier.model_.load_state_dict(best_state)
    wall_seconds = time.time() - started
    return FinetuneOutcome(model=classifier,
                           eval_model_factory=lambda: evaluation_clone(classifier, cfg),
                           train_losses=train_losses, ref_acc_curve=ref_acc_curve,
                           wall_seconds=wall_seconds, n_params_trained=n_params_trained,
                           best_epoch=best_epoch)


def icl_rowscores(outcome: FinetuneOutcome, support_X: pd.DataFrame, support_y: np.ndarray,
                  query_X: pd.DataFrame, query_y: np.ndarray) -> np.ndarray:
    """Per-record correctness of the fine-tuned model on a query frame (0/1, paired-test ready)."""
    assert isinstance(support_X, pd.DataFrame) and isinstance(query_X, pd.DataFrame), (
        "the fine-tuned evaluators take DataFrames so both frames share one encoding vocabulary")
    X_support, X_query = shared_feature_matrices(support_X, query_X)
    (y_support, y_query), _classes = class_codes(support_y, query_y)
    model = outcome.eval_model_factory()
    model.fit(X_support, y_support)
    return (model.predict(X_query) == y_query).astype(float)


def icl_predictions(outcome: FinetuneOutcome, support_X: pd.DataFrame, support_y: np.ndarray,
                    query_X: pd.DataFrame, query_y: np.ndarray) -> dict:
    """Return predictions and class probabilities for the query records."""
    assert isinstance(support_X, pd.DataFrame) and isinstance(query_X, pd.DataFrame), (
        "the fine-tuned evaluators take DataFrames so both frames share one encoding vocabulary")
    X_support, X_query = shared_feature_matrices(support_X, query_X)
    (y_support, y_query), classes = class_codes(support_y, query_y)
    model = outcome.eval_model_factory()
    model.fit(X_support, y_support)
    proba = np.asarray(model.predict_proba(X_query))
    index = np.argmax(proba, axis=1)
    encoder = getattr(model, "label_encoder_", None)
    predicted = encoder.inverse_transform(index) if encoder is not None else index
    return {"correct": (predicted == y_query).astype(float), "y_true": np.asarray(y_query),
            "y_pred": np.asarray(predicted), "proba": proba,
            "proba_codes": np.asarray(model.classes_), "classes": np.asarray(classes)}


def evaluate_finetuned(outcome: FinetuneOutcome, support_X: pd.DataFrame, support_y: np.ndarray,
                       test_X: pd.DataFrame, test_y: np.ndarray) -> float:
    """Accuracy of the fine-tuned model on a test frame, with the support set loaded in context."""
    return float(icl_rowscores(outcome, support_X, support_y, test_X, test_y).mean())
