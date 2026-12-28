"""Provide model adapters for scoring and training."""
from carveprep.models.base import FoundationModelAdapter
from carveprep.models.proxy_sklearn import lgbm_column_scorer, logreg_column_scorer, probe_rowscores
from carveprep.models.qwen_text import QwenTextAdapter, build_loss_mask
from carveprep.models.tabpfn_v2 import TabPFNv2Adapter, as_frame, supports_target

__all__ = ["FoundationModelAdapter", "TabPFNv2Adapter", "QwenTextAdapter",
           "probe_rowscores", "lgbm_column_scorer", "logreg_column_scorer",
           "build_loss_mask", "as_frame", "supports_target"]
