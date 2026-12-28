"""Measure held-out losses by record and slice to update the next round's prior."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import ErrorType, CARVEPrepConfig
from carveprep.training.finetune_data import class_codes, shared_feature_matrices
from carveprep.training.finetune_loop import FinetuneOutcome
from carveprep.utils.contracts import EvidenceMatrices, SliceReport, TrainingSet
from carveprep.utils.logger import get_logger
from carveprep.utils.normalize import normalize_to_01

_LOG = get_logger(__name__)
_FLOOR = 1e-12


def crossfit_row_loss(outcome: FinetuneOutcome, train: TrainingSet, k_folds: int,
                      seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Held-out cross entropy and correctness per training record under the fine-tuned model."""
    n_records = len(train.X)
    folds = int(min(k_folds, n_records))
    assert folds >= 2, f"cross-fit diagnosis needs at least 2 folds, got {folds} for n={n_records}"
    features = shared_feature_matrices(train.X)[0]
    (codes,), _classes = class_codes(train.y)
    assignment = np.zeros(n_records, dtype=int)
    assignment[np.random.RandomState(seed).permutation(n_records)] = np.arange(n_records) % folds
    loss = np.zeros(n_records, dtype=float)
    correct = np.zeros(n_records, dtype=float)
    for fold in range(folds):
        query = np.flatnonzero(assignment == fold)
        context = np.flatnonzero(assignment != fold)
        assert len(np.unique(codes[context])) > 1, (
            f"fold {fold} leaves a single class in the context; lower k_folds")
        model = outcome.eval_model_factory()
        model.fit(features[context], codes[context])
        proba = model.predict_proba(features[query])
        seen = {int(c): j for j, c in enumerate(np.asarray(model.classes_))}
        column = np.array([seen.get(int(c), -1) for c in codes[query]])
        picked = np.where(column >= 0, proba[np.arange(len(query)), np.maximum(column, 0)], 0.0)
        loss[query] = -np.log(np.clip(picked, _FLOOR, 1.0))
        correct[query] = (np.asarray(model.classes_)[proba.argmax(axis=1)] == codes[query])
    return loss, correct


def _slice_rows(keys: list[tuple[str, int, np.ndarray]], loss: np.ndarray,
                correct: np.ndarray) -> list[dict]:
    """Aggregate held-out loss and accuracy over each slice mask."""
    rows = []
    for slice_key, error_type, mask in keys:
        if int(mask.sum()) == 0:
            continue
        rows.append({"slice_key": slice_key, "error_type": int(error_type), "n": int(mask.sum()),
                     "holdout_loss": float(loss[mask].mean()),
                     "holdout_acc": float(correct[mask].mean())})
    return rows


def diagnose(outcome: FinetuneOutcome, train: TrainingSet, blob_meta: dict,
             evidence: EvidenceMatrices, cfg: CARVEPrepConfig, k_folds: int = 5) -> SliceReport:
    """Diagnose the fine-tuned model per slice and feed the loss back into the cell prior."""
    kept = np.asarray(train.kept_index, dtype=int).reshape(-1)
    assert kept.size == len(train.X), f"kept_index {kept.size} != training rows {len(train.X)}"
    loss, correct = crossfit_row_loss(outcome, train, k_folds, cfg.seed)

    error_type = np.asarray(evidence.error_type)[kept]
    keys: list[tuple[str, int, np.ndarray]] = [
        (f"error_type={ErrorType(code).name}", int(code), (error_type == int(code)).any(axis=1))
        for code in sorted({int(c) for c in np.unique(error_type) if int(c) != int(ErrorType.NONE)})]
    keys.append(("error_type=NONE", int(ErrorType.NONE), (error_type == int(ErrorType.NONE)).all(axis=1)))

    fds = list(blob_meta.get("fds", []))
    if fds:
        lhs = fds[0][0]
        table = train.X.copy()
        table[blob_meta["label_column"]] = train.y
        assert lhs in table.columns, f"FD lhs {lhs!r} is neither a feature nor the label column"
        values = table[lhs].astype(str).to_numpy()
        for value in pd.unique(values):
            mask = values == value
            if int(mask.sum()) >= 2:
                keys.append((f"fd_lhs={lhs}={value}", int(ErrorType.FD_VIOLATION), mask))
    else:
        _LOG.info("no functional dependency given, slicing by error type only")

    slices = pd.DataFrame(_slice_rows(keys, loss, correct)).sort_values(
        "holdout_loss", ascending=False, ignore_index=True)

    updated_prior = np.asarray(evidence.prior_score, dtype=float).copy()
    boost = cfg.feedback_prior_boost * normalize_to_01(loss)
    suspect = np.asarray(evidence.suspect, dtype=bool)[kept]
    updated_prior[kept] = np.maximum(updated_prior[kept], np.where(suspect, boost[:, None], 0.0))
    return SliceReport(slices=slices, row_loss=loss, updated_prior=updated_prior,
                       round=int(blob_meta.get("round", 0)))
