"""Collect evidence, allocate actions and prepare data for training or inference."""
from __future__ import annotations

import time

import numpy as np

from carveprep.utils.logger import get_logger

_LOG = get_logger(__name__)
import pandas as pd

from carveprep.api._assemble import assemble_allocation
from carveprep.config import ConsumerEnd, CARVEPrepConfig
from carveprep.core.adoption.adopt import Scorer, adopt_policy, probe_order
from carveprep.core.adoption.candidate_policies import build_candidates
from carveprep.core.evidence.typed_channels import collect_evidence
from carveprep.core.ranking.lexicographic_rank import record_rank
from carveprep.core.signals.prior_score import (RESIDUAL_CLIP, prior_score, record_prior,
                                           reference_record_prior)
from carveprep.utils.contracts import (AllocationResult, DatasetBlob, EvidenceMatrices, SliceReport,
                                  SupportSet, TrainingSet)


class CARVEPrep:
    """Prepare a table by assigning an action to each record."""

    def __init__(self, cfg: CARVEPrepConfig | None = None, adapter: object | None = None) -> None:
        """Store the configuration and optional model adapter."""
        self.cfg = cfg or CARVEPrepConfig()
        self.adapter = adapter

    def collect(self, blob: DatasetBlob,
                reference_frame: pd.DataFrame | None = None) -> EvidenceMatrices:
        """Compute typed evidence and the configured record and cell priors."""
        if blob.modality == "text":
            return self._collect_text(blob, reference_frame)
        cfg = self._cfg_for(blob)
        features = self._features(blob)
        cells = (prior_score(blob.dirty, cfg.prior_backend, cfg.prior_k_folds, cfg.prior_max_rows,
                             cfg.seed, cfg.device, self._fm_scorer())
                 if cfg.cell_prior else np.zeros(blob.dirty.shape, dtype=float))
        fds = list(blob.fds)
        if cfg.mine_dependencies and reference_frame is not None:
            from carveprep.core.evidence.dependency_mining import mine_dependencies
            mined = mine_dependencies(reference_frame[features], blob.fds, cfg)
            _LOG.info("mined %d dependencies on the reference frame: %s", len(mined), mined)
            fds = fds + mined
        evidence = collect_evidence(blob.dirty, fds, cfg, cells)
        evidence.dependencies = fds
        if cfg.model_repair:
            from carveprep.core.signals.prior_score import cell_predictions
            unverified = np.asarray(evidence.suspect, dtype=bool) & ~np.asarray(evidence.gate_passed, dtype=bool)
            columns = [j for j in range(blob.dirty.shape[1]) if unverified[:, j].any()
                       and blob.dirty.columns[j] != blob.label_column]
            evidence.model_candidate, evidence.model_confidence = cell_predictions(
                blob.dirty, cfg.prior_backend, cfg.prior_k_folds, cfg.prior_max_rows, cfg.seed,
                self._fm_scorer(), columns)
            if reference_frame is not None:
                from carveprep.core.risk.proposer_gate import calibrate_proposer
                calibration = calibrate_proposer(reference_frame[features], fds, cfg, self._fm_scorer())
                evidence.model_threshold = calibration.threshold
                _LOG.info("proposer gate: threshold %.2f from %d proposals, %d written, %d wrong",
                          calibration.threshold, calibration.n_proposals, calibration.n_written,
                          calibration.n_wrong_written)
        if (reference_frame is not None and cfg.prior_reducible
                and blob.label_column in reference_frame.columns):
            label_features = (self._repaired_features(blob.dirty, evidence, features)
                              if cfg.label_after_repair else blob.dirty[features])
            loss, identification = reference_record_prior(
                label_features, blob.dirty[blob.label_column],
                reference_frame[features], reference_frame[blob.label_column],
                cfg.prior_backend, cfg.seed, cfg.device, self._fm_scorer(), blob.task_type)
            if blob.task_type == "regression":
                evidence.record_prior = loss
                evidence.label_contradicted = self._contradicted(identification, blob.task_type, cfg)
            else:
                # Normalize the clipped log ratio of marginal to conditional label probability.
                base_rate = self._base_rates(blob.dirty[blob.label_column], reference_frame[blob.label_column])
                own = np.clip(np.asarray(identification, dtype=float).reshape(-1), 1e-9, 1.0)
                deficit = np.log(base_rate / own)
                n_classes = max(2, int(pd.Series(reference_frame[blob.label_column]).astype(str).nunique()))
                evidence.record_prior = np.clip(deficit, 0.0, np.log(n_classes)) / np.log(n_classes)
                evidence.label_contradicted = own <= cfg.label_contradiction_ratio * base_rate
        else:
            evidence.record_prior = record_prior(blob.dirty[features], blob.dirty[blob.label_column],
                                                 cfg.prior_backend, cfg.prior_k_folds, cfg.seed,
                                                 cfg.device, self._fm_scorer(), blob.task_type)
        if (reference_frame is not None and blob.task_type == "classification"
                and blob.label_column in reference_frame.columns):
            from carveprep.core.allocation.action_value import influence_deficit
            shared = [c for c in features if c in reference_frame.columns]
            evidence.influence_score = influence_deficit(
                blob.dirty[shared], blob.dirty[blob.label_column],
                reference_frame[shared], reference_frame[blob.label_column], cfg.seed)
        return evidence

    def _collect_text(self, blob: DatasetBlob,
                      reference_frame: pd.DataFrame | None) -> EvidenceMatrices:
        """Combine text evidence with base-model response losses scaled by a reference quantile."""
        from carveprep.core.evidence.text_channels import collect_text_evidence
        assert self.adapter is not None, "the instruction lane scores its prior with a text adapter"
        assert reference_frame is not None, "scaling response losses requires a reference frame"
        cache = self._cfg_for(blob).extra.get("text_loss_cache")
        record_nll = self.adapter.nll(blob.dirty) if cache is None else cache.losses(blob.dirty)
        return collect_text_evidence(blob.dirty, self._cfg_for(blob), record_nll,
                                     self.adapter.nll(reference_frame))

    @staticmethod
    def _repaired_features(df: pd.DataFrame, evidence: EvidenceMatrices,
                           features: list[str]) -> pd.DataFrame:
        """Copy the features and apply validated repairs before testing the labels."""
        positions = [df.columns.get_loc(name) for name in features]
        values = df[features].to_numpy(dtype=object).copy()
        gated = np.asarray(evidence.gate_passed, dtype=bool)[:, positions]
        candidate = np.asarray(evidence.candidate, dtype=object)[:, positions]
        rows, cols = np.where(gated)
        values[rows, cols] = candidate[rows, cols]
        return pd.DataFrame(values, index=df.index, columns=features)

    @staticmethod
    def _base_rates(labels: pd.Series, reference_labels: pd.Series) -> np.ndarray:
        """Base rate of every record's own label on the reference frame, floored at one reference record."""
        ref = pd.Series(reference_labels).astype(str)
        share = ref.value_counts(normalize=True)
        floor = 1.0 / max(len(ref), 1)
        return pd.Series(labels).astype(str).map(share).fillna(floor).clip(lower=floor).to_numpy(dtype=float)

    @staticmethod
    def _contradicted(identification: np.ndarray, task_type: str, cfg: CARVEPrepConfig) -> np.ndarray:
        """Apply the label probability or squared residual threshold for the task."""
        values = np.asarray(identification, dtype=float).reshape(-1)
        if task_type == "regression":
            return values >= cfg.label_contradiction_z2 / RESIDUAL_CLIP
        return values <= cfg.label_contradiction_prob

    def allocate(self, blob: DatasetBlob, reference_frame: pd.DataFrame | None = None,
                 evidence: EvidenceMatrices | None = None,
                 consumer: ConsumerEnd | None = None,
                 init_state: dict | None = None,
                 acceptance_frame: pd.DataFrame | None = None) -> AllocationResult:
        """Rank records, compare candidate preparations and return the selected allocation.

        Pass held-out records as acceptance_frame to exclude them from evidence and candidate construction.
        """
        cfg = self._cfg_for(blob)
        if consumer is ConsumerEnd.TRAIN_SET:
            # Use the in-context probe for single-stage adoption.
            cfg = cfg.with_updates(adoption_probe="icl" if cfg.adoption_stage == "icl_only" else "finetune")
        elif consumer is ConsumerEnd.SUPPORT_SET:
            cfg = cfg.with_updates(adoption_probe="icl" if self.adapter is not None else "proxy")
        evidence = self.collect(blob, reference_frame) if evidence is None else evidence
        record_score = record_rank(evidence, cfg)
        if cfg.action_rule != "value" and "action_values" in cfg.extra:
            cfg = cfg.with_updates(extra={name: value for name, value in cfg.extra.items() if name != "action_values"})
        elif cfg.action_rule == "value" and "action_values" not in cfg.extra:
            cfg = cfg.with_updates(extra={**cfg.extra,
                                          "action_values": self._action_values(blob, cfg, evidence)})
        fds = evidence.dependencies if evidence.dependencies is not None else list(blob.fds)
        candidates = build_candidates(blob.dirty, fds, blob, cfg, reference_frame,
                                      evidence, record_score)
        scoring_frame = reference_frame
        if acceptance_frame is not None and reference_frame is not None:
            scoring_frame = pd.concat([reference_frame, acceptance_frame], ignore_index=True)
            scoring_frame.attrs["acceptance_mask"] = np.concatenate(
                [np.zeros(len(reference_frame), dtype=bool), np.ones(len(acceptance_frame), dtype=bool)])
        if cfg.bo_candidates and reference_frame is not None:
            cfg = cfg.with_updates(extra={**cfg.extra, "bo_evidence": evidence, "bo_record_score": record_score})
            cheap = "icl" if self.adapter is not None else "proxy"
            candidates = {**candidates, **self._bo_candidates(candidates, reference_frame, blob, cfg,
                                                              self._adoption_scorer(cheap, cfg))}
        if blob.modality == "text":
            from carveprep.core.adoption.text_probe import text_adopt
            chosen, scores = text_adopt(candidates, reference_frame, blob, cfg, self.adapter,
                                        cfg.extra.get("text_loss_cache"))
        elif cfg.adoption_probe == "finetune":
            chosen, scores = self._two_stage_adopt(candidates, scoring_frame, blob, cfg, init_state)
        elif cfg.adoption_stage == "icl_only" and isinstance(cfg.extra.get("adoption_trace"), dict):
            screen_trace: dict = {}
            started = time.perf_counter()
            chosen, scores = adopt_policy(candidates, scoring_frame, blob, cfg,
                                          self._adoption_scorer(cfg.adoption_probe, cfg), trace=screen_trace)
            cfg.extra["adoption_trace"].update(
                candidate_order=list(candidates), screen_probe=cfg.adoption_probe, screen=screen_trace,
                finetune={}, finalists=[], chosen=chosen,
                reference_index=None if scoring_frame is None else scoring_frame.index.tolist(),
                seconds={"screen": time.perf_counter() - started, "finetune": 0.0})
        else:
            chosen, scores = adopt_policy(candidates, scoring_frame, blob, cfg,
                                          self._adoption_scorer(cfg.adoption_probe, cfg))
        return assemble_allocation(chosen, candidates, blob.dirty, fds, evidence,
                                   record_score, cfg, scores)

    def _two_stage_adopt(self, candidates: dict, reference_frame: pd.DataFrame | None,
                         blob: DatasetBlob, cfg: CARVEPrepConfig,
                         init_state: dict | None = None) -> tuple[str, dict]:
        """Screen candidates in context and compare the shortlisted tables after post-training."""
        from carveprep.core.adoption.adopt import topk_candidates
        trace = cfg.extra.get("adoption_trace")
        trace = trace if isinstance(trace, dict) and not cfg.adoption_racing else None
        screen_trace = {} if trace is not None else None
        finetune_trace = {} if trace is not None else None
        screen_details = [] if trace is not None else None
        finetune_details = [] if trace is not None else None
        first_probe = "icl" if self.adapter is not None else "proxy"
        screen_started = time.perf_counter()
        _, screen = adopt_policy(candidates, reference_frame, blob, cfg,
                                 self._adoption_scorer(first_probe, cfg, probe_details=screen_details),
                                 trace=screen_trace)
        screen_seconds = time.perf_counter() - screen_started
        if cfg.adoption_order_only:
            shortlist = probe_order(screen, list(candidates), cfg.adoption_finetune_budget)
        elif cfg.adoption_finalists > 0:
            # Limit post-training to the configured number of finalists.
            from carveprep.core.adoption.adopt import matched_shortlist
            shortlist = matched_shortlist(screen, int(cfg.adoption_finalists), list(candidates))
        else:
            shortlist = topk_candidates(screen, cfg.adoption_topk, list(candidates))
        finalists = {name: candidates[name] for name in shortlist if name in candidates}
        started = time.perf_counter()
        if cfg.adoption_racing and reference_frame is not None:
            from carveprep.core.adoption.adopt import race_adopt
            from carveprep.core.adoption.icl_probe import finetune_rowscores

            def run_scorer(train_df, weights, reference_df, label, task, features, run_index):
                del task
                return finetune_rowscores(cfg, train_df, weights, reference_df, label, features,
                                          init_state=init_state, runs=1, first_run=run_index)

            chosen, verified = race_adopt(finalists, reference_frame, blob, cfg, run_scorer)
        else:
            chosen, verified = adopt_policy(finalists, reference_frame, blob, cfg,
                                            self._adoption_scorer("finetune", cfg, init_state,
                                                                  probe_details=finetune_details),
                                            trace=finetune_trace)
        finetune_seconds = time.perf_counter() - started
        if trace is not None:
            screen_trace["details"] = dict(zip(screen_trace.get("scored_order", []), screen_details))
            finetune_trace["details"] = dict(zip(finetune_trace.get("scored_order", []), finetune_details))
            trace.update(candidate_order=list(candidates), screen_probe=first_probe,
                         candidates={name: (table.copy(deep=True), None if weights is None else weights.copy())
                                     for name, (table, weights) in candidates.items()},
                         reference_index=None if reference_frame is None else reference_frame.index.tolist(),
                         screen=screen_trace, finetune=finetune_trace, finalists=list(finalists), chosen=chosen,
                         seconds={"screen": screen_seconds, "finetune": finetune_seconds})
        scores = {name: screen.get(name) for name in candidates}
        scores.update({f"{name}|finetune": value for name, value in verified.items()})
        scores["n_finetuned"] = len(finalists)
        scores["finetune_seconds"] = round(finetune_seconds, 2)
        return chosen, scores

    def execute(self, result: AllocationResult, blob: DatasetBlob,
                consumer: ConsumerEnd) -> TrainingSet | SupportSet:
        """Turn the four actions into the consumer's input: a training set or a support set."""
        from carveprep.training.action_executor import execute_support_actions, execute_training_actions
        features = self._features(blob)
        if consumer is ConsumerEnd.TRAIN_SET:
            return execute_training_actions(result, blob.label_column, features)
        return execute_support_actions(result, blob.label_column, features, self._cfg_for(blob))

    def diagnose(self, outcome: object, train: TrainingSet, blob: DatasetBlob,
                 evidence: EvidenceMatrices) -> SliceReport:
        """Per-record held-out loss of the trained model, sliced by error type and FD group."""
        from carveprep.training.slice_diagnosis import diagnose
        from carveprep.training.closed_loop import _blob_meta
        return diagnose(outcome, train, _blob_meta(blob, 0), evidence, self._cfg_for(blob))

    def run_round(self, blob: DatasetBlob, reference_frame: pd.DataFrame | None, round_index: int,
                  prior: np.ndarray | None = None) -> object:
        """One closed-loop round: collect, allocate, execute, train, evaluate, diagnose."""
        from carveprep.training.closed_loop import run_round
        return run_round(blob=blob, cfg=self._cfg_for(blob), reference_frame=reference_frame,
                         adapter=self.adapter, round_index=round_index, prior=prior)

    def _cfg_for(self, blob: DatasetBlob) -> CARVEPrepConfig:
        """The config with the table's sequential flag attached, which selects spike over outlier."""
        return self.cfg.with_updates(extra={**self.cfg.extra, "is_timeseries": blob.is_timeseries})

    @staticmethod
    def _features(blob: DatasetBlob) -> list[str]:
        """Feature columns of the blob, label excluded, every one present in the dirty table."""
        wanted = blob.feature_columns or list(blob.dirty.columns)
        return [c for c in wanted if c in blob.dirty.columns and c != blob.label_column]

    def _fm_scorer(self):
        """The adapter's per-cell scorer for the TabPFN prior backend, or None for the proxies."""
        return None if self.adapter is None else self.adapter.per_cell_scorer


    def _action_values(self, blob: DatasetBlob, cfg: CARVEPrepConfig,
                       evidence: EvidenceMatrices) -> np.ndarray:
        """Estimate the change in utility for each record and action."""
        if blob.modality == "text":
            # Use instruction perturbations for text records.
            from carveprep.core.allocation.text_action_value import text_action_values
            fds = evidence.dependencies if evidence.dependencies is not None else list(blob.fds)
            return text_action_values(blob.dirty, evidence, cfg, self.adapter, fds)
        from carveprep.core.allocation.action_value import (fit_action_values, record_features)
        from carveprep.core.allocation.record_allocator import unresolved_structural
        features_list = self._features(blob)
        fds = evidence.dependencies if evidence.dependencies is not None else list(blob.fds)
        model = fit_action_values(blob.dirty, blob.label_column, features_list, fds, cfg,
                                  n_episodes=cfg.value_episodes, rate=cfg.value_inject_rate,
                                  adapter=self.adapter)
        del features_list
        columns = list(blob.dirty.columns)
        unresolved = unresolved_structural(evidence, columns, fds)
        state = record_features(blob.dirty, evidence, blob.dirty[blob.label_column], unresolved,
                                cfg.state_influence)
        return model.predict(state)

    def _bo_candidates(self, candidates: dict, reference_frame: pd.DataFrame, blob: DatasetBlob,
                       cfg: CARVEPrepConfig, scorer) -> dict:
        """Build candidate allocations from the highest-scoring GP search points."""
        from carveprep.core.adoption.bo_search import KNOBS, gp_ucb_search, top_knobs
        from carveprep.core.adoption.candidate_policies import PolicyMeta
        from carveprep.core.allocation.record_allocator import allocate_records
        from carveprep.utils.metrics import paired_rowscores
        meta = PolicyMeta.of(blob)
        scorer = scorer or paired_rowscores          # the proxy probe is the default scorer of adopt_policy
        evidence, record_score = cfg.extra["bo_evidence"], cfg.extra["bo_record_score"]
        cap = max(cfg.cleaning_fractions)
        bounds = np.array([[0.05, cap], [0.25, 1.5], [0.1, 0.6]])
        built: dict[tuple, tuple] = {}

        def table_for(knobs):
            if knobs not in built:
                knob_cfg = cfg.with_updates(**dict(zip(KNOBS[1:], knobs[1:])))
                allocation = allocate_records(blob.dirty, evidence, record_score, knobs[0], knob_cfg,
                                              evidence.dependencies if evidence.dependencies is not None else blob.fds,
                                              cfg.extra.get("action_values"))
                built[knobs] = (allocation.repaired, allocation.sample_weight)
            return built[knobs]

        def evaluate(knobs):
            table, weights = table_for(knobs)
            rows = scorer(table, weights, reference_frame, meta.label_column, meta.task_type,
                          meta.feature_columns)
            return None if rows is None else float(np.mean(rows))

        results = gp_ucb_search(evaluate, bounds, n_init=min(6, cfg.bo_evaluations), n_total=cfg.bo_evaluations,
                                beta=2.0, seed=cfg.seed)
        out = {}
        for k, result in enumerate(top_knobs(results, cfg.bo_top)):
            f, slope, w_min = result.knobs
            out[f"bo{k + 1}@{f:.2f}/{slope:.2f}/{w_min:.2f}"] = table_for(result.knobs)
        return out

    def _adoption_scorer(self, probe: str | None = None, cfg: CARVEPrepConfig | None = None,
                         init_state: dict | None = None,
                         probe_details: list[dict] | None = None) -> Scorer | None:
        """Return the configured scorer for comparing candidate tables."""
        cfg = self.cfg if cfg is None else cfg
        probe = cfg.adoption_probe if probe is None else probe
        assert probe in ("proxy", "icl", "finetune"), f"unknown adoption_probe {probe!r}"
        if probe == "proxy":
            return None
        if probe == "finetune":
            from carveprep.core.adoption.icl_probe import finetune_rowscores

            def finetune_scorer(train_df: pd.DataFrame, weights: np.ndarray | None,
                                reference_df: pd.DataFrame, label: str, task: str,
                                features: list[str] | None) -> np.ndarray | None:
                del task
                detail = None if probe_details is None else {}
                if probe_details is not None:
                    probe_details.append(detail)
                return finetune_rowscores(cfg, train_df, weights, reference_df, label, features,
                                          init_state=init_state, trace=detail)

            return finetune_scorer
        from carveprep.core.adoption.icl_probe import icl_rowscores
        adapter = self.adapter
        assert adapter is not None, "adoption_probe='icl' needs a foundation-model adapter"

        def scorer(train_df: pd.DataFrame, weights: np.ndarray | None, reference_df: pd.DataFrame,
                   label: str, task: str, features: list[str] | None) -> np.ndarray | None:
            del task
            detail = None if probe_details is None else {}
            if probe_details is not None:
                probe_details.append(detail)
            return icl_rowscores(adapter, train_df, weights, reference_df, label, features,
                                 cfg.min_survivor_fraction, trace=detail, weighted=cfg.weighted_probe,
                                 draws=cfg.probe_draws, seed=cfg.seed)

        return scorer
