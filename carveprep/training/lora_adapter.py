"""Attach and merge low-rank adapters for TabPFN-v2 post-training."""
from __future__ import annotations

import copy
import re

import peft
import torch

from carveprep.config import CARVEPrepConfig
from carveprep.utils.logger import get_logger

_LOG = get_logger(__name__)


def wrap_lora(classifier, cfg: CARVEPrepConfig):
    """Attach LoRA to the classifier's ``model_`` in place and return the classifier."""
    assert hasattr(classifier, "model_") and classifier.model_ is not None, (
        "wrap_lora needs a materialised model_; call get_preprocessed_datasets first")
    assert not is_lora_wrapped(classifier.model_), "classifier.model_ is already LoRA-wrapped"
    targets = [name for name, module in classifier.model_.named_modules()
               if isinstance(module, torch.nn.Linear) and re.match(cfg.lora_target_regex, name)]
    assert targets, f"lora_target_regex {cfg.lora_target_regex!r} matched no nn.Linear module"
    lora_config = peft.LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                  lora_dropout=cfg.lora_dropout,
                                  target_modules=cfg.lora_target_regex)
    classifier.model_ = peft.get_peft_model(classifier.model_, lora_config)
    report = trainable_parameter_report(classifier.model_)
    _LOG.info("lora attached to %d modules, %d/%d parameters trainable",
              len(report["matched_module_names"]), report["trainable"], report["total"])
    return classifier


def is_lora_wrapped(model: torch.nn.Module) -> bool:
    """True when the module is a peft wrapper around the base transformer."""
    return isinstance(model, peft.PeftModel)


def trainable_parameter_report(model: torch.nn.Module) -> dict:
    """Count total and trainable parameters and name the modules that host an adapter."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    matched = sorted({name for name, module in model.named_modules()
                      if isinstance(module, peft.tuners.lora.LoraLayer)})
    trainable_names = sorted(name for name, p in model.named_parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable),
            "matched_module_names": matched, "trainable_parameter_names": trainable_names}


def merged_evaluation_module(model: torch.nn.Module) -> torch.nn.Module:
    """Merge the adapter into a copy of the transformer for evaluation."""
    assert is_lora_wrapped(model), "merged_evaluation_module expects a LoRA-wrapped module"
    merged = copy.deepcopy(model).merge_and_unload()
    for parameter in merged.parameters():
        parameter.requires_grad_(True)
    return merged
