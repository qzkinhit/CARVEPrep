"""Test weighted TabPFN post-training and LoRA on CPU."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tabpfn")

from carveprep.config import CARVEPrepConfig
from carveprep.training.finetune_loop import evaluate_finetuned, finetune_tabpfn
from carveprep.training.weighted_loss import weighted_query_loss
from carveprep.utils.contracts import TrainingSet

pytestmark = pytest.mark.slow

N_TRAIN, N_TEST, N_FEATURES = 200, 80, 5


def _synthetic(seed: int = 0):
    """A separable two-class problem with a fifth of the training labels flipped."""
    rng = np.random.default_rng(seed)
    columns = [f"f{j}" for j in range(N_FEATURES)]
    x_train = rng.normal(size=(N_TRAIN, N_FEATURES))
    y_train = (x_train[:, 0] + 0.5 * x_train[:, 1] > 0).astype(int)
    noisy = rng.choice(N_TRAIN, N_TRAIN // 5, replace=False)
    y_dirty = y_train.copy()
    y_dirty[noisy] = 1 - y_dirty[noisy]
    weight = np.ones(N_TRAIN)
    weight[noisy] = 0.25
    x_test = rng.normal(size=(N_TEST, N_FEATURES))
    y_test = (x_test[:, 0] + 0.5 * x_test[:, 1] > 0).astype(int)
    return (pd.DataFrame(x_train, columns=columns), y_dirty.astype(str), weight,
            pd.DataFrame(x_test, columns=columns), y_test.astype(str))


def _config(**overrides) -> CARVEPrepConfig:
    """A CPU configuration small enough for a test."""
    return CARVEPrepConfig(device="cpu", finetune_epochs=1, finetune_steps_per_epoch=2,
                      finetune_n_estimators=1, early_stop_patience=1, **overrides)


def test_weighted_query_loss_respects_its_weights():
    logits = torch.tensor([[[4.0, -4.0, 4.0], [-4.0, 4.0, -4.0]]])       # (1, C=2, Nq=3)
    labels = torch.tensor([[0, 1, 1]])
    full = weighted_query_loss(logits, labels, torch.ones(3))
    masked = weighted_query_loss(logits, labels, torch.tensor([1.0, 1.0, 0.0]))
    assert torch.isfinite(full) and torch.isfinite(masked)
    assert masked < full, "dropping the one badly predicted record must lower the weighted loss"


def test_post_training_runs_and_the_weights_reach_the_objective():
    x_train, y_dirty, weight, x_test, y_test = _synthetic()
    training = TrainingSet(X=x_train, y=y_dirty, sample_weight=weight,
                           kept_index=np.arange(len(x_train)))
    outcome = finetune_tabpfn(training, _config(), None, False, 0)
    assert outcome.train_losses and all(np.isfinite(outcome.train_losses))
    assert outcome.wall_seconds > 0 and outcome.n_params_trained > 0
    accuracy = evaluate_finetuned(outcome, x_train, y_dirty, x_test, y_test)
    assert 0.0 <= accuracy <= 1.0

    zero = weight.copy()
    zero[0] = 0.0
    with pytest.raises(AssertionError):
        finetune_tabpfn(TrainingSet(X=x_train, y=y_dirty, sample_weight=zero,
                                    kept_index=np.arange(len(x_train))), _config(), None, False, 0)


def test_lora_trains_the_feed_forward_blocks_only():
    peft = pytest.importorskip("peft")
    from carveprep.training.lora_adapter import trainable_parameter_report
    x_train, y_dirty, weight, _, _ = _synthetic(1)
    training = TrainingSet(X=x_train, y=y_dirty, sample_weight=weight,
                           kept_index=np.arange(len(x_train)))
    outcome = finetune_tabpfn(training, _config(), None, True, 0)
    report = trainable_parameter_report(outcome.model.model_)
    assert report["trainable"] < report["total"], "LoRA must freeze the backbone"
    assert report["matched_module_names"], "LoRA matched no module"
    assert all("mlp" in name or "linear" in name for name in report["matched_module_names"])
