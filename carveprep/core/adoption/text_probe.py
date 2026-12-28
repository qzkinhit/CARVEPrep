"""Screen instruction tables by response loss and post-train shortlisted candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.core.adoption.adopt import Scorer, adopt_policy, topk_candidates
from carveprep.core.adoption.candidate_policies import PolicyMeta
from carveprep.core.adoption.icl_probe import MIN_PROBE_RECORDS
from carveprep.models.qwen_text import MICRO_BATCH

PROBE_STEPS = 200        # Maximum optimizer steps for shortlist fine-tuning.
RECORD_KEY = ("instruction", "input", "response")


class ResponseLossCache:
    """Cache base-model loss by instruction, input and response."""

    def __init__(self, adapter, batch_size: int = MICRO_BATCH) -> None:
        self.adapter = adapter
        self.batch_size = int(batch_size)
        self._loss: dict[tuple[str, str, str], float] = {}

    @staticmethod
    def keys(records: pd.DataFrame) -> list[tuple[str, str, str]]:
        """The identity of every record: its three fields as they stand."""
        return [tuple(str(v) for v in row)
                for row in records[list(RECORD_KEY)].astype(str).to_numpy()]

    def prime(self, records: pd.DataFrame, losses: np.ndarray) -> "ResponseLossCache":
        """Store previously computed response losses by record."""
        values = np.asarray(losses, dtype=float).reshape(-1)
        assert values.size == len(records), "primed losses must have one entry per record"
        self._loss.update(dict(zip(self.keys(records), values.tolist())))
        return self

    def losses(self, records: pd.DataFrame) -> np.ndarray:
        """Compute uncached base-model response losses and return all losses in row order."""
        keys = self.keys(records)
        missing = [i for i, key in enumerate(keys) if key not in self._loss]
        if missing:
            fresh = self.adapter.nll(records.iloc[missing], self.batch_size)
            self._loss.update({keys[i]: float(value) for i, value in zip(missing, fresh)})
        return np.asarray([self._loss[key] for key in keys], dtype=float)


def _kept(weights: np.ndarray | None, n: int, min_survivor_fraction: float) -> np.ndarray | None:
    """Return positive-weight indices or None below the minimum count."""
    weight = np.ones(n) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    keep = np.flatnonzero(weight > 0.0)
    floor = max(MIN_PROBE_RECORDS, int(np.ceil(min_survivor_fraction * n)))
    return None if keep.size < floor else keep


def shortlist_scorer(cache: ResponseLossCache, cfg: CARVEPrepConfig) -> Scorer:
    """Score a candidate by the negative weighted mean base-model response loss of its kept records."""

    def score(train_df: pd.DataFrame, weights: np.ndarray | None, reference_df: pd.DataFrame,
              label: str, task: str, features: list[str] | None) -> np.ndarray | None:
        del label, task, features
        keep = _kept(weights, len(train_df), cfg.min_survivor_fraction)
        if keep is None:
            return None
        weight = (np.ones(len(train_df)) if weights is None
                  else np.asarray(weights, dtype=float).reshape(-1))[keep]
        loss = cache.losses(train_df.iloc[keep])
        return np.full(len(reference_df), -float(np.average(loss, weights=weight)))

    return score


def probe_scorer(adapter, cfg: CARVEPrepConfig, budget: int = PROBE_STEPS) -> Scorer:
    """Post-train on a candidate for ``budget`` steps and score every reference record by minus its loss."""
    from carveprep.models.qwen_text import release_model
    batch_size = int(cfg.extra.get("batch_size", MICRO_BATCH))

    def score(train_df: pd.DataFrame, weights: np.ndarray | None, reference_df: pd.DataFrame,
              label: str, task: str, features: list[str] | None) -> np.ndarray | None:
        del label, task, features
        keep = _kept(weights, len(train_df), cfg.min_survivor_fraction)
        if keep is None:
            return None
        model = adapter.finetune(train_df, weights, budget, batch_size)
        rows = -adapter.model_nll(model, reference_df, batch_size)
        release_model(model)
        return rows

    return score


def text_adopt(candidates: dict[str, tuple[pd.DataFrame, np.ndarray | None]],
               reference_frame: pd.DataFrame | None, blob_meta: object, cfg: CARVEPrepConfig,
               adapter, cache: ResponseLossCache | None = None) -> tuple[str, dict]:
    """Screen the spectrum on the base-model loss, then post-train the shortlist and adopt on it."""
    assert reference_frame is not None, "the instruction lane adopts on a clean reference frame"
    del blob_meta
    meta = PolicyMeta.of({"label_column": "response", "task_type": "text",
                          "feature_columns": ["instruction", "input"], "is_timeseries": False})
    cache = ResponseLossCache(adapter) if cache is None else cache
    _, screen = adopt_policy(candidates, reference_frame, meta, cfg, shortlist_scorer(cache, cfg))
    shortlist = topk_candidates(screen, cfg.adoption_topk)
    finalists = {name: candidates[name] for name in shortlist if name in candidates}
    budget = int(cfg.extra.get("probe_steps", PROBE_STEPS))
    chosen, verified = adopt_policy(finalists, reference_frame, meta, cfg,
                                    probe_scorer(adapter, cfg, budget))
    scores = {name: screen.get(name) for name in candidates}
    scores.update({f"{name}|finetune": value for name, value in verified.items()})
    return chosen, scores
