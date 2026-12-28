"""Provide shared data structures, encoders, metrics and numeric utilities."""
from carveprep.utils.contracts import AllocationResult, DatasetBlob, EvidenceMatrices, SliceReport, SupportSet, TrainingSet
from carveprep.utils.encoding import ordinal_encode
from carveprep.utils.logger import get_logger
from carveprep.utils.metrics import (detection_metrics, downstream_metric, paired_rowscores, redr_metric,
                                repair_quality)
from carveprep.utils.normalize import clip_to_01, normalize_to_01
from carveprep.utils.numeric_canon import (canonical_numeric_column, dominant_template_share, format_template,
                                      lossless_numeral)
from carveprep.utils.robust_stats import despike_series, mad_z
from carveprep.utils.sentinels import SENTINELS, is_sentinel, missing_mask

__all__ = ["AllocationResult", "DatasetBlob", "EvidenceMatrices", "SliceReport", "SupportSet", "TrainingSet",
           "SENTINELS", "canonical_numeric_column", "clip_to_01", "despike_series", "detection_metrics",
           "dominant_template_share", "downstream_metric", "format_template", "get_logger", "is_sentinel",
           "lossless_numeral", "mad_z", "missing_mask", "normalize_to_01", "ordinal_encode",
           "paired_rowscores", "redr_metric", "repair_quality"]
