"""Build instruction data splits and evaluate preparation strategies with a language model."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from carveprep.api import CARVEPrep
from carveprep.config import ConsumerEnd, CARVEPrepConfig
from carveprep.core.adoption.candidate_policies import (deleteall_policy, downweightall_policy,
                                                   repairall_policy)
from carveprep.core.adoption.text_probe import PROBE_STEPS, ResponseLossCache
from carveprep.core.evidence.text_channels import collect_text_evidence, near_duplicate_witness, record_text
from carveprep.detectors.text_injector import (INPUT_COLUMN, INSTRUCTION_COLUMN, RESPONSE_COLUMN,
                                          inject_text_mixture, text_error_spec)
from carveprep.models.qwen_text import MICRO_BATCH, QwenTextAdapter, release_model
from carveprep.utils.contracts import DatasetBlob, EvidenceMatrices
from posttrain.tabpfn_lane.common import DegenerateArm, action_counts

FEATURE_COLUMNS = [INSTRUCTION_COLUMN, INPUT_COLUMN]
# Use the response as the prediction target.
TEXT_FDS = [(INSTRUCTION_COLUMN, RESPONSE_COLUMN)]
MIN_CONSUMER_RECORDS = 8
Prepared = tuple[pd.DataFrame, np.ndarray]


def text_config(seed: int, device: str, cleaning_fraction: float, probe_steps: int = PROBE_STEPS,
                adoption_topk: int = 3) -> CARVEPrepConfig:
    """Configure the preparation rules for instruction records."""
    return CARVEPrepConfig(action_rule="evidence", seed=seed, device=device, cleaning_fractions=(cleaning_fraction,),
                      delete_min_unresolved=1, candidate_spectrum="anchors",
                      adoption_probe="finetune", adoption_topk=adoption_topk,
                      extra={"probe_steps": int(probe_steps)})


def inject_training(train_df: pd.DataFrame, rho: float, seed: int,
                    error_type: str = "mixture") -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Contaminate the training part only, at rate rho per family, and keep the family masks."""
    return inject_text_mixture(train_df.reset_index(drop=True), text_error_spec(rho, error_type), seed)


@dataclass
class TextContext:
    """Inputs and recorded outputs of an instruction preparation strategy."""
    split: object                    # TextSplit: clean train, reference frame, held-out test
    dirty: pd.DataFrame              # contaminated training records, row-aligned with split.train_df
    families: dict                   # injected-family record masks, one per family
    cfg: CARVEPrepConfig
    adapter: QwenTextAdapter
    cache: ResponseLossCache
    evidence: EvidenceMatrices
    cleaning_fraction: float = 0.3
    info: dict = field(default_factory=dict)
    value_options: dict = field(default_factory=dict)   # probe settings of the text value path
    plan_files: dict = field(default_factory=dict)      # parent arm -> stored records.csv

    @property
    def budget(self) -> int:
        """Return the rounded-up record budget."""
        return int(math.ceil(self.cleaning_fraction * len(self.dirty)))

    @property
    def record_loss(self) -> np.ndarray:
        """Base-model response loss given each training instruction and its input."""
        return self.cache.losses(self.dirty)


def build_context(split, rho: float, seed: int, adapter: QwenTextAdapter, cfg: CARVEPrepConfig,
                  cleaning_fraction: float, error_type: str = "mixture",
                  batch_size: int = MICRO_BATCH) -> TextContext:
    """Inject the training part, score it once with the base model and collect the text evidence."""
    dirty, families = inject_training(split.train_df, rho, seed, error_type)
    cache = ResponseLossCache(adapter, batch_size)
    cache.prime(dirty, adapter.nll(dirty, batch_size))
    evidence = collect_text_evidence(dirty, cfg, cache.losses(dirty),
                                     adapter.nll(split.reference_df, batch_size))
    return TextContext(split=split, dirty=dirty, families=families,
                       cfg=cfg.with_updates(extra={**cfg.extra, "text_loss_cache": cache,
                                                  "batch_size": int(batch_size)}),
                       adapter=adapter, cache=cache, evidence=evidence,
                       cleaning_fraction=cleaning_fraction)


def text_blob(ctx: TextContext) -> DatasetBlob:
    """Wrap the contaminated training records and their task metadata in a dataset object."""
    return DatasetBlob(name="alpaca", dirty=ctx.dirty, clean=None, fds=TEXT_FDS,
                       label_column=RESPONSE_COLUMN, task_type="text",
                       feature_columns=FEATURE_COLUMNS, modality="text")


def run_nofix(ctx: TextContext) -> Prepared:
    """Return the contaminated instruction pool unchanged."""
    return ctx.dirty, np.ones(len(ctx.dirty))


def run_deleteall(ctx: TextContext) -> Prepared:
    """Delete every record carrying a suspect field."""
    table, weight = deleteall_policy(ctx.dirty, ctx.evidence)
    return table, np.asarray(weight, dtype=float)


def run_repairall(ctx: TextContext) -> Prepared:
    """Write every gate-verified canonical response, regardless of the record's action."""
    table, _ = repairall_policy(ctx.dirty, ctx.evidence)
    return table, np.ones(len(table))


def run_downweightall(ctx: TextContext) -> Prepared:
    """Set the weight of suspect instructions to the minimum."""
    table, weight = downweightall_policy(ctx.dirty, ctx.evidence, ctx.cfg)
    return table, np.asarray(weight, dtype=float)


def run_random_delete(ctx: TextContext) -> Prepared:
    """Delete a uniform random sample within the record budget."""
    weight = np.ones(len(ctx.dirty))
    victims = np.random.default_rng(ctx.cfg.seed).choice(len(ctx.dirty),
                                                         size=min(ctx.budget, len(ctx.dirty)),
                                                         replace=False)
    weight[victims] = 0.0
    return ctx.dirty, weight


def run_ref_loss_delete(ctx: TextContext) -> Prepared:
    """Delete the records with the largest base-model response losses up to the record budget."""
    weight = np.ones(len(ctx.dirty))
    weight[np.argsort(-ctx.record_loss, kind="stable")[: ctx.budget]] = 0.0
    return ctx.dirty, weight


def run_dedup_only(ctx: TextContext) -> Prepared:
    """Remove near-duplicate records."""
    witness = near_duplicate_witness(record_text(ctx.dirty))
    weight = np.ones(len(ctx.dirty))
    weight[list(witness)] = 0.0
    ctx.info["n_duplicates"] = int(len(witness))
    return ctx.dirty, weight


def run_carveprep(ctx: TextContext) -> Prepared:
    """The allocation at the shared record budget, adopted by the two-stage rule on the reference frame."""
    if ctx.cfg.action_rule == "value":
        return _run_carveprep_value(ctx, ctx.cfg)
    blob = text_blob(ctx)
    result = CARVEPrep(cfg=ctx.cfg, adapter=ctx.adapter).allocate(blob, reference_frame=ctx.split.reference_df,
                                                             evidence=ctx.evidence,
                                                             consumer=ConsumerEnd.TRAIN_SET)
    ctx.info.update(result.counts())
    ctx.info["chosen_policy"] = result.chosen_policy
    # Store the adopted actions for export to records.csv.
    ctx.info["_records"] = pd.DataFrame({
        "action": np.asarray(result.action, dtype=int),
        "sample_weight": np.asarray(result.sample_weight, float),
        "label_contradicted": np.asarray(ctx.evidence.label_contradicted, dtype=bool)})
    return result.repaired, result.sample_weight


def _deletion_only(ctx: TextContext, parent: str) -> Prepared:
    """Retain the parent policy's deletions and restore all other records to unit weight."""
    import json
    import os
    path = ctx.plan_files.get(parent)
    assert path and os.path.exists(path), f"no stored plan of {parent!r} for this cell: {path!r}"
    plan = pd.read_csv(path)
    assert len(plan) == len(ctx.dirty), f"plan has {len(plan)} records, pool has {len(ctx.dirty)}"
    action = plan["action"].to_numpy(dtype=int)
    from carveprep.config import Action
    weight = np.where(action == int(Action.DELETE), 0.0, 1.0)
    contradicted = plan["label_contradicted"].to_numpy(dtype=bool)
    parent_info = os.path.join(os.path.dirname(path), "info.json")
    chosen = ""
    if os.path.exists(parent_info):
        with open(parent_info) as handle:
            chosen = str(json.load(handle).get("row", {}).get("chosen_policy", ""))
    ctx.info["chosen_policy"] = chosen
    ctx.info["deletion_only"] = {
        "parent": parent, "plan": path, "parent_chosen_policy": chosen,
        "parent_counts": {"repair": int((action == int(Action.REPAIR)).sum()),
                          "downweight": int((action == int(Action.DOWNWEIGHT)).sum()),
                          "delete": int((action == int(Action.DELETE)).sum())},
        "delete_rejected_response": int(((action == int(Action.DELETE)) & contradicted).sum()),
        "delete_other": int(((action == int(Action.DELETE)) & ~contradicted).sum())}
    ctx.info["_records"] = pd.DataFrame({"action": np.where(weight == 0.0, int(Action.DELETE), int(Action.RETAIN)),
                                         "sample_weight": weight, "label_contradicted": contradicted})
    return ctx.dirty, weight


def run_carveprep_delonly(ctx: TextContext) -> Prepared:
    """Apply deletions from the evidence-based allocation."""
    return _deletion_only(ctx, "carveprep")


def run_carveprep_value_delonly(ctx: TextContext) -> Prepared:
    """Apply deletions from the learned allocation."""
    return _deletion_only(ctx, "carveprep_value")


def run_carveprep_value(ctx: TextContext) -> Prepared:
    """The same allocation and adoption with learned action values in place of the evidence rule."""
    return _run_carveprep_value(ctx, ctx.cfg.with_updates(action_rule="value"))


def _run_carveprep_value(ctx: TextContext, cfg: CARVEPrepConfig) -> Prepared:
    """Fit action values from text perturbations and compare the resulting preparations."""
    import time as _time
    from carveprep.core.allocation.record_allocator import budget_mask
    report: dict = {}
    reference_nll = ctx.cache.losses(ctx.split.reference_df)
    cfg = cfg.with_updates(extra={**cfg.extra, "text_reference_nll": reference_nll,
                                  "text_value_report": report, "assemble_with_values": True,
                                  "text_value_options": dict(ctx.value_options)})
    started = _time.perf_counter()
    blob = text_blob(ctx)
    result = CARVEPrep(cfg=cfg, adapter=ctx.adapter).allocate(blob, reference_frame=ctx.split.reference_df,
                                                         evidence=ctx.evidence,
                                                         consumer=ConsumerEnd.TRAIN_SET)
    action = np.asarray(result.action, dtype=int)
    contradicted = np.asarray(ctx.evidence.label_contradicted, dtype=bool)
    fraction = float(result.chosen_policy.split("@")[1]) if result.chosen_policy.startswith("carveprep@") \
        else max(cfg.cleaning_fractions)
    in_budget = budget_mask(np.asarray(result.record_score, dtype=float), fraction)
    values = np.asarray(report.pop("_values", np.zeros((len(action), 4))), dtype=float)
    report["adopted"] = result.chosen_policy
    report["prep_seconds"] = round(_time.perf_counter() - started, 2)
    report["composition"] = {
        "delete_rejected_response": int(((action == 3) & contradicted).sum()),
        "delete_by_value": int(((action == 3) & ~contradicted).sum()),
        "downweight": int((action == 1).sum()), "repair": int((action == 2).sum()),
        "retain_in_budget": int(((action == 0) & in_budget).sum()), "budget": int(in_budget.sum()),
    }
    report["candidate_scores"] = {k: (None if v is None else float(v))
                                  for k, v in (result.candidate_scores or {}).items()
                                  if not isinstance(v, (dict, list))}
    ctx.info.update(result.counts())
    ctx.info["chosen_policy"] = result.chosen_policy
    ctx.info["value"] = report
    ctx.info["_records"] = pd.DataFrame({
        "action": action, "sample_weight": np.asarray(result.sample_weight, float),
        "label_contradicted": contradicted, "in_budget": in_budget,
        **{f"v_{a}": values[:, i] for i, a in enumerate(("retain", "downweight", "repair", "delete"))}})
    return result.repaired, result.sample_weight


STRATEGIES: dict[str, Callable[[TextContext], Prepared]] = {
    "nofix": run_nofix, "deleteall": run_deleteall, "repairall": run_repairall,
    "downweightall": run_downweightall, "random_delete": run_random_delete,
    "ref_loss_delete": run_ref_loss_delete, "dedup_only": run_dedup_only, "carveprep": run_carveprep,
    "carveprep_value": run_carveprep_value,
    "carveprep_delonly": run_carveprep_delonly, "carveprep_value_delonly": run_carveprep_value_delonly,
}


def consumer_test_loss(ctx: TextContext, prepared: Prepared, budget: int = 0,
                       batch_size: int = MICRO_BATCH) -> float:
    """Training-side consumer: LoRA post-training on the prepared pool, mean loss on the held-out records."""
    records, weight = prepared
    keep = np.flatnonzero(np.asarray(weight, dtype=float) > 0.0)
    if keep.size < MIN_CONSUMER_RECORDS:
        raise DegenerateArm(f"{keep.size} records left for the training-set consumer")
    model = ctx.adapter.finetune(records, weight, budget, batch_size)
    loss = ctx.adapter.evaluate(model, ctx.split.test_df, batch_size)
    release_model(model)
    return loss


def text_action_counts(ctx: TextContext, prepared: Prepared) -> dict[str, int]:
    """Count record actions in the prepared text pool."""
    counts = action_counts(ctx.dirty, prepared[0], prepared[1])
    return {key: counts[key] for key in ("n_repaired", "n_deleted", "n_downweighted", "n_acted")}
