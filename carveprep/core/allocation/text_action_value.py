"""Estimate the value of each action on instruction records using perturbation trials."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from carveprep.config import Action, ErrorType, CARVEPrepConfig
from carveprep.utils.contracts import EvidenceMatrices

N_ACTIONS = 4
SUBSETS_PER_ACTION = 3            # Number of treated subsets per action and episode.
SCORING_SHARE = 0.3               # share of the working table held aside as the scoring subset per episode
DEFAULT_SCORE_RECORDS = 128       # scoring records read per episode
DEFAULT_DEMOS = 3                 # demonstrations in front of each scoring record
DEFAULT_DEMO_TOKENS = 256         # token cap of one demonstration (prompt and response)
DEFAULT_ICL_BATCH = 4             # scoring sequences per forward pass of the in-context probe
DEFAULT_LORA_STEPS = 30           # optimizer steps of the short LoRA probe
DEMO_SEPARATOR = "\n\n"
TEXT_VALUE_FEATURES = (
    "tier_max", "tier_sum", "n_gated", "n_unresolved", "n_suspect", "record_prior", "structural_max",
    "is_duplicate", "is_format", "is_truncation", "label_contradicted", "log_response_chars", "has_input",
)


def text_record_features(frame: pd.DataFrame, evidence: EvidenceMatrices,
                         fds: list[tuple[str, str]]) -> np.ndarray:
    """Build the state features for each instruction record."""
    from carveprep.core.allocation.record_allocator import label_contradicted, unresolved_structural
    n = len(frame)
    suspect = np.asarray(evidence.suspect, dtype=bool)
    tier = np.asarray(evidence.tier, dtype=float)
    unresolved = unresolved_structural(evidence, list(frame.columns), fds)
    prior = np.zeros(n) if evidence.record_prior is None else np.asarray(evidence.record_prior, float)
    kinds = np.asarray(evidence.error_type)
    response = frame["response"].astype(str)
    columns = [
        tier.max(axis=1), tier.sum(axis=1), np.asarray(evidence.gate_passed, bool).sum(axis=1),
        unresolved.sum(axis=1), suspect.sum(axis=1), prior,
        np.asarray(evidence.structural_evidence, float).max(axis=1),
        (kinds == int(ErrorType.DUPLICATE)).any(axis=1), (kinds == int(ErrorType.FORMAT)).any(axis=1),
        (kinds == int(ErrorType.TRUNCATION)).any(axis=1), label_contradicted(evidence, n),
        np.log1p(response.str.len().to_numpy(dtype=float)),
        (frame["input"].astype(str).str.strip().str.len() > 0).to_numpy(),
    ]
    return np.column_stack(columns).astype(float)


def repaired_records(frame: pd.DataFrame, evidence: EvidenceMatrices) -> dict[int, tuple[str, str, str]]:
    """Apply validated repair candidates and index the resulting records by position."""
    gated = np.asarray(evidence.gate_passed, dtype=bool) & (np.asarray(evidence.candidate, dtype=object)
                                                           != None)    # noqa: E711
    rows: dict[int, tuple[str, str, str]] = {}
    values = frame[["instruction", "input", "response"]].astype(str).to_numpy(dtype=object)
    for r in np.flatnonzero(gated.any(axis=1)):
        record = values[r].copy()
        for c in np.flatnonzero(gated[r]):
            record[c] = str(evidence.candidate[r, c])
        rows[int(r)] = (str(record[0]), str(record[1]), str(record[2]))
    return rows


class IclProbe:
    """Minus the mean in-context loss of a scoring subset, with demonstrations drawn from a treated pool."""

    def __init__(self, adapter, pool: pd.DataFrame, scoring: pd.DataFrame, seed: int,
                 demos: int = DEFAULT_DEMOS, demo_tokens: int = DEFAULT_DEMO_TOKENS,
                 batch_size: int = DEFAULT_ICL_BATCH) -> None:
        self.adapter = adapter
        self.demos = int(demos)
        self.demo_tokens = int(demo_tokens)
        self.batch_size = int(batch_size)
        self.separator = adapter._encode(DEMO_SEPARATOR)
        values = pool[["instruction", "input", "response"]].astype(str).to_numpy()
        self.pool_ids = [self._demo_ids(row) for row in values]
        self.targets = adapter.encode_frame(scoring)
        rng = np.random.default_rng(seed)
        m, n = len(self.targets), len(self.pool_ids)
        self.order = np.argsort(rng.random((m, n)), axis=1)
        self.inclusion = rng.random((m, n))
        self.n_scored = 0
        self.seconds = 0.0
        self.base_sets = self._demo_sets(np.ones(n))
        self.base_losses = self._losses(self.base_sets, {}, range(m))

    def _demo_ids(self, record) -> list[int]:
        """Token ids of one demonstration: prompt and response, capped, then the separator."""
        ids, _ = self.adapter.encode_record(record[0], record[1], record[2])
        return list(ids[: self.demo_tokens]) + list(self.separator)

    def _demo_sets(self, weight: np.ndarray) -> list[tuple[int, ...]]:
        """For each scoring record the first ``demos`` pool records of its order that its draw includes."""
        sets = []
        for j in range(len(self.targets)):
            row = self.order[j]
            included = row[self.inclusion[j, row] < weight[row]]
            sets.append(tuple(int(i) for i in included[: self.demos]))
        return sets

    def _losses(self, sets, overrides: dict[int, list[int]], which) -> np.ndarray:
        """In-context loss of the scoring records listed in ``which`` under the given demonstration sets."""
        import torch
        started = time.perf_counter()
        which = list(which)
        out = np.full(len(self.targets), np.nan)
        sequences = []
        for j in which:
            prefix: list[int] = []
            for i in sets[j]:
                prefix.extend(overrides.get(i, self.pool_ids[i]))
            ids, prompt_len = self.targets[j]
            sequences.append((prefix + list(ids), len(prefix) + int(prompt_len)))
        model = self.adapter.model
        with torch.no_grad():
            for start in range(0, len(sequences), self.batch_size):
                batch = sequences[start:start + self.batch_size]
                losses = self.adapter._record_losses(model, batch).detach().float().cpu().numpy()
                for offset, value in enumerate(losses):
                    out[which[start + offset]] = float(value)
        self.n_scored += len(which)
        self.seconds += time.perf_counter() - started
        return out

    def record_losses(self, weight: np.ndarray,
                      repaired: dict[int, tuple[str, str, str]] | None = None) -> np.ndarray:
        """Reuse baseline losses for records with unchanged demonstrations."""
        overrides = {i: self._demo_ids(rec) for i, rec in (repaired or {}).items()}
        sets = self._demo_sets(np.asarray(weight, dtype=float))
        changed = [j for j, s in enumerate(sets)
                   if s != self.base_sets[j] or any(i in overrides for i in s)]
        losses = self.base_losses.copy()
        if changed:
            fresh = self._losses(sets, overrides, changed)
            losses[changed] = fresh[changed]
        return losses

    def utility(self, weight: np.ndarray, repaired: dict[int, tuple[str, str, str]] | None = None) -> float:
        """Return the negative mean loss on the scoring subset."""
        return -float(np.mean(self.record_losses(weight, repaired)))

    @property
    def base_utility(self) -> float:
        return -float(np.mean(self.base_losses))


def short_lora(adapter, records: pd.DataFrame, weight: np.ndarray, steps: int, batch_size: int, seed: int):
    """Train the adapter for a fixed number of LoRA steps using the same seed across trials."""
    import torch
    from peft import LoraConfig, get_peft_model
    from carveprep.models.qwen_text import (ACCUMULATED_SEQUENCES, FINETUNE_LR, LORA_ALPHA, LORA_DROPOUT,
                                            LORA_R, LORA_TARGETS)
    torch.manual_seed(int(seed))
    weight = np.asarray(weight, dtype=float).reshape(-1)
    order = np.random.default_rng(int(seed)).permutation(len(records))
    order = order[weight[order] > 0.0]
    model = get_peft_model(adapter.load_base(),
                           LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=list(LORA_TARGETS),
                                      lora_dropout=LORA_DROPOUT, task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for parameter in trainable:
        parameter.data = parameter.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=FINETUNE_LR)
    accumulation = max(1, ACCUMULATED_SEQUENCES // int(batch_size))
    needed = int(steps) * accumulation * int(batch_size)
    order = order[:needed]
    encoded = adapter.encode_frame(records.iloc[order])
    model.train()
    done, pending = 0, 0
    for start in range(0, len(order), int(batch_size)):
        batch = encoded[start:start + int(batch_size)]
        batch_weight = torch.tensor(weight[order[start:start + int(batch_size)]], dtype=torch.float32,
                                    device=adapter.device)
        losses = adapter._record_losses(model, batch)
        ((losses * batch_weight).sum() / batch_weight.sum() / accumulation).backward()
        pending += 1
        if pending == accumulation:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            done, pending = done + 1, 0
            if done >= int(steps):
                break
    if pending:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    model.eval()
    return model


class LoraProbe:
    """Minus the mean scoring loss after a short LoRA post-training on the treated pool."""

    def __init__(self, adapter, pool: pd.DataFrame, scoring: pd.DataFrame, seed: int,
                 steps: int = DEFAULT_LORA_STEPS, batch_size: int = 8) -> None:
        self.adapter = adapter
        self.pool = pool.reset_index(drop=True)
        self.scoring = scoring
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.n_scored = 0
        self.seconds = 0.0
        self.base_losses = self.record_losses(np.ones(len(self.pool)))

    def record_losses(self, weight: np.ndarray,
                      repaired: dict[int, tuple[str, str, str]] | None = None) -> np.ndarray:
        from carveprep.models.qwen_text import release_model
        started = time.perf_counter()
        frame = self.pool.copy()
        for i, rec in (repaired or {}).items():
            frame.iloc[int(i), [frame.columns.get_loc(c) for c in ("instruction", "input", "response")]] = rec
        model = short_lora(self.adapter, frame, np.asarray(weight, dtype=float), self.steps, self.batch_size,
                           self.seed)
        losses = self.adapter.model_nll(model, self.scoring, self.batch_size)
        release_model(model)
        self.n_scored += len(self.scoring)
        self.seconds += time.perf_counter() - started
        return losses

    def utility(self, weight: np.ndarray, repaired: dict[int, tuple[str, str, str]] | None = None) -> float:
        return -float(np.mean(self.record_losses(weight, repaired)))

    @property
    def base_utility(self) -> float:
        return -float(np.mean(self.base_losses))


def make_probe(kind: str, adapter, pool: pd.DataFrame, scoring: pd.DataFrame, seed: int, options: dict):
    """Construct the requested in-context or LoRA probe."""
    if kind == "lora":
        return LoraProbe(adapter, pool, scoring, seed, options.get("lora_steps", DEFAULT_LORA_STEPS),
                         options.get("batch_size", 8))
    assert kind == "icl", f"unknown text value probe {kind!r}"
    return IclProbe(adapter, pool, scoring, seed, options.get("demos", DEFAULT_DEMOS),
                    options.get("demo_tokens", DEFAULT_DEMO_TOKENS),
                    options.get("icl_batch", DEFAULT_ICL_BATCH))


def scoring_candidates(score_idx: np.ndarray, working_evidence: EvidenceMatrices | None, score_filter: str) -> np.ndarray:
    """Select eligible scoring positions from the held-out records."""
    if score_filter == "none" or working_evidence is None:
        return np.arange(len(score_idx))
    assert score_filter == "clean_evidence", f"unknown score_filter {score_filter!r}"
    suspect = np.asarray(working_evidence.suspect, dtype=bool).any(axis=1)
    rejected = (np.zeros(len(suspect), dtype=bool) if working_evidence.label_contradicted is None
                else np.asarray(working_evidence.label_contradicted, dtype=bool))
    allowed = ~(suspect | rejected)
    return np.flatnonzero(allowed[score_idx])


def fit_text_action_values(dirty: pd.DataFrame, cfg: CARVEPrepConfig, adapter, cache,
                           reference_nll: np.ndarray, fds: list[tuple[str, str]],
                           options: dict | None = None, report: dict | None = None,
                           working_evidence: EvidenceMatrices | None = None):
    """Fit one gradient-boosted regressor per action from perturbation trials on the working table."""
    from lightgbm import LGBMRegressor
    from sklearn.model_selection import train_test_split

    from carveprep.core.evidence.text_channels import collect_text_evidence
    from carveprep.detectors.text_injector import inject_text_mixture, text_error_spec

    options = dict(options or {})
    kind = str(options.get("scorer", "icl"))
    n_score = int(options.get("score_records", DEFAULT_SCORE_RECORDS))
    score_filter = str(options.get("score_filter", "none"))
    rate = float(cfg.value_inject_rate)
    started = time.perf_counter()
    rows_x, rows_y, rows_a, episodes = [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    table = dirty.reset_index(drop=True)
    for _episode in range(int(cfg.value_episodes)):
        seed = int(rng.integers(0, 10_000))
        pool_idx, score_idx = train_test_split(np.arange(len(table)), test_size=SCORING_SHARE,
                                               random_state=seed)
        pool = table.iloc[pool_idx].reset_index(drop=True)
        scoring_all = table.iloc[score_idx].reset_index(drop=True)
        allowed = scoring_candidates(score_idx, working_evidence, score_filter)
        pick = np.sort(np.random.default_rng(seed).choice(allowed, size=min(n_score, allowed.size),
                                                          replace=False))
        scoring = scoring_all.iloc[pick].reset_index(drop=True)
        injected, _masks = inject_text_mixture(pool, text_error_spec(rate), seed)
        del _masks                       # Sample treatment groups from suspect records.
        evidence = collect_text_evidence(injected, cfg, cache.losses(injected), reference_nll)
        features = text_record_features(injected, evidence, fds)
        eligible = np.flatnonzero(np.asarray(evidence.suspect, dtype=bool).any(axis=1))
        info = {"seed": seed, "n_pool": int(len(injected)), "n_scoring": int(len(scoring)),
                "n_scoring_allowed": int(allowed.size),
                "n_eligible": int(eligible.size), "trials": []}
        if eligible.size < 8:
            info["skipped"] = "fewer than 8 eligible records"
            episodes.append(info)
            continue
        probe = make_probe(kind, adapter, injected, scoring, seed, options)
        base = probe.base_utility
        repairs = repaired_records(injected, evidence)
        info.update(base_utility=base, n_repairable=int(len(repairs)))
        for action in (Action.DELETE, Action.DOWNWEIGHT, Action.REPAIR):
            if action is Action.REPAIR and not repairs:
                continue
            for _ in range(SUBSETS_PER_ACTION):
                size = int(rng.integers(max(2, eligible.size // 6), max(3, eligible.size // 2) + 1))
                treated = rng.choice(eligible, size=min(size, eligible.size), replace=False)
                weight = np.ones(len(injected))
                rewritten = None
                if action is Action.DELETE:
                    weight[treated] = 0.0
                elif action is Action.DOWNWEIGHT:
                    weight[treated] = cfg.min_weight
                else:
                    rewritten = {int(i): repairs[int(i)] for i in treated if int(i) in repairs}
                trial = probe.utility(weight, rewritten)
                marginal = (trial - base) / float(treated.size)
                rows_x.append(features[treated])
                rows_y.append(np.full(treated.size, marginal))
                rows_a.append(np.full(treated.size, int(action)))
                info["trials"].append({"action": action.name.lower(), "size": int(treated.size),
                                       "delta": float(trial - base)})
        info.update(probe_records_scored=int(probe.n_scored), probe_seconds=round(probe.seconds, 2))
        episodes.append(info)
    assert rows_x, "the text value estimator saw no usable episode"
    features_all = np.vstack(rows_x)
    targets_all = np.concatenate(rows_y)
    actions_all = np.concatenate(rows_a)
    models = []
    for action in range(N_ACTIONS):
        selected = actions_all == action
        model = LGBMRegressor(n_estimators=80, num_leaves=15, learning_rate=0.08, verbose=-1,
                              random_state=cfg.seed, min_child_samples=10)
        if selected.sum() >= 20:
            model.fit(features_all[selected], targets_all[selected])
        else:
            model.fit(features_all[:20], np.zeros(min(20, len(features_all))))
        models.append(model)
    if report is not None:
        report.update(scorer=kind, options={k: v for k, v in options.items()}, inject_rate=rate,
                      n_episodes=int(cfg.value_episodes), subsets_per_action=SUBSETS_PER_ACTION,
                      n_trials=int(sum(len(e["trials"]) for e in episodes)),
                      n_training_rows={a.name.lower(): int((actions_all == int(a)).sum()) for a in Action},
                      fit_seconds=round(time.perf_counter() - started, 2),
                      probe_records_scored=int(sum(e.get("probe_records_scored", 0) for e in episodes)),
                      episodes=episodes, feature_names=list(TEXT_VALUE_FEATURES))
    return models


def text_action_values(dirty: pd.DataFrame, evidence: EvidenceMatrices, cfg: CARVEPrepConfig, adapter,
                       fds: list[tuple[str, str]]) -> np.ndarray:
    """Estimated gain per record and action on the working table, shape (n, 4), columns in Action order."""
    cache = cfg.extra.get("text_loss_cache")
    reference_nll = cfg.extra.get("text_reference_nll")
    assert cache is not None and reference_nll is not None, \
        "the text value path needs the loss cache and the reference frame's loss in cfg.extra"
    report = cfg.extra.get("text_value_report")
    options = dict(cfg.extra.get("text_value_options") or {})
    models = fit_text_action_values(dirty, cfg, adapter, cache, np.asarray(reference_nll, float), fds,
                                    options, report, working_evidence=evidence)
    state = text_record_features(dirty.reset_index(drop=True), evidence, fds)
    values = np.column_stack([model.predict(state) for model in models])
    values[:, int(Action.RETAIN)] = 0.0
    if report is not None:
        best = values.argmax(axis=1)
        positive = values.max(axis=1) > 0.0
        report["working_table_argmax"] = {a.name.lower(): int(((best == int(a)) & positive).sum())
                                          for a in Action}
        report["working_table_no_positive"] = int((~positive).sum())
        report["_values"] = values.copy()
    return values
