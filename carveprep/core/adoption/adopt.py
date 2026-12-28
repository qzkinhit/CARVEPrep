"""Compare candidate tables against NoFix using paired scores."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from carveprep.config import AdoptionRule, CARVEPrepConfig
from carveprep.core.adoption.bootstrap_rule import bootstrap_adopt, corrected_p_beat, paired_bootstrap_gain
from carveprep.core.adoption.candidate_policies import EXTERNAL_MARK, PolicyMeta
from carveprep.core.adoption.certified_rule import certified_verdict
from carveprep.utils.metrics import downstream_metric, paired_rowscores

Scorer = Callable[[pd.DataFrame, "np.ndarray | None", pd.DataFrame, str, str, "list[str] | None"],
                  "np.ndarray | None"]


def adopt_policy(candidates: dict[str, tuple[pd.DataFrame, np.ndarray | None]],
                 reference_frame: pd.DataFrame | None, blob_meta: object, cfg: CARVEPrepConfig,
                 scorer: Scorer | None = None,
                 trace: dict | None = None) -> tuple[str, dict[str, float | None]]:
    """Return the selected policy and the mean score of each candidate."""
    assert "nofix" in candidates, "the candidate spectrum must contain the no-fix anchor"
    meta = PolicyMeta.of(blob_meta)
    label, task = meta.label_column, meta.task_type
    nofix_df = candidates["nofix"][0]
    if label is None or label not in nofix_df.columns:
        return f"carveprep@{max(cfg.cleaning_fractions)}", {}
    features = meta.feature_columns
    if reference_frame is not None and label in reference_frame.columns:
        return _adopt_on_reference(candidates, reference_frame, label, task, features, cfg,
                                   scorer or paired_rowscores, trace)
    return _adopt_in_pool(candidates, label, task, features, cfg)


def acceptance_mask(n: int, fraction: float, seed: int) -> np.ndarray | None:
    """Select a seeded subset of reference records for the adoption test."""
    if fraction <= 0.0:
        return None
    assert fraction < 1.0, f"acceptance_fraction must lie in [0,1), got {fraction}"
    held = int(np.ceil(fraction * n))
    assert 0 < held < n, f"acceptance share {fraction} leaves no development records on {n}"
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng(seed).permutation(n)[:held]] = True
    return mask


def _adopt_on_reference(candidates: dict[str, tuple[pd.DataFrame, np.ndarray | None]],
                        reference_frame: pd.DataFrame, label: str, task: str,
                        features: list[str] | None, cfg: CARVEPrepConfig,
                        scorer: Scorer, trace: dict | None = None) -> tuple[str, dict[str, float | None]]:
    """Paired sweep over the candidates on the reference frame under the configured rule."""
    nofix_df = candidates["nofix"][0]
    certified = AdoptionRule(cfg.adoption_rule) is AdoptionRule.CERTIFIED
    if trace is not None:
        trace.update(candidate_order=list(candidates), scored_order=[], row_scores={})

    def score(name, table, weights):
        rows = scorer(table, weights, reference_frame, label, task, features)
        if trace is not None:
            trace["scored_order"].append(name)
            trace["row_scores"][name] = None if rows is None else rows.copy()
        return rows

    base_rows = score("nofix", nofix_df, None)
    if base_rows is None:
        if trace is not None:
            trace.update(chosen="nofix", scores={})
        return "nofix", {}
    carried = getattr(reference_frame, "attrs", {}).get("acceptance_mask")
    held = (np.asarray(carried, dtype=bool).reshape(-1) if carried is not None
            else acceptance_mask(base_rows.size, cfg.acceptance_fraction, cfg.seed))
    if held is not None:
        assert held.size == base_rows.size, "acceptance mask must cover the scored reference records"
        if not held.any() or held.all():
            held = None
    develop = slice(None) if held is None else ~held
    scores: dict[str, float | None] = {"nofix": round(float(base_rows[develop].mean()), 4)}
    evalues: dict[str, float] = {}
    acceptance_gains: dict[str, float] = {}
    n_candidates = max(len(candidates) - 1, 1)
    p_min = corrected_p_beat(cfg.bootstrap_p_beat, n_candidates) if cfg.adoption_multiplicity \
        else cfg.bootstrap_p_beat
    chosen, best_gain = "nofix", 0.0
    for name, (table, weights) in candidates.items():
        if name == "nofix":
            continue
        rows = score(name, table, weights)
        if rows is None:
            scores[name] = None
            continue
        scores[name] = round(float(rows[develop].mean()), 4)
        tested = rows if held is None else rows[held]
        anchor = base_rows if held is None else base_rows[held]
        diff = tested - anchor
        if held is not None:
            acceptance_gains[name] = float(diff.mean())
        if certified:
            adopted, evalues[name] = certified_verdict(diff, n_candidates, cfg.adopt_eps, cfg.adopt_delta,
                                                       cfg.switch_margin, best_gain)
            gain = float(diff.mean())
        else:
            gain, p_beat = paired_bootstrap_gain(tested, anchor, cfg.bootstrap_n, cfg.seed)
            adopted = bootstrap_adopt(gain, p_beat, cfg.switch_margin, best_gain, p_min)
        if adopted:
            chosen, best_gain = name, gain
    if trace is not None:
        trace.update(chosen=chosen, scores=scores.copy(), p_min=p_min, evalues=evalues.copy(),
                     acceptance_index=None if held is None else np.flatnonzero(held).tolist())
    if certified:
        scores.update({f"{name}|evalue": round(value, 3) for name, value in evalues.items()})
    if held is not None:
        # Measure the mean paired gain on the acceptance subset.
        scores.update({f"{name}|acc_gain": round(float(gain_held), 4) for name, gain_held in acceptance_gains.items()})
    return chosen, scores


def race_adopt(candidates: dict[str, tuple[pd.DataFrame, np.ndarray | None]],
               reference_frame: pd.DataFrame, blob_meta: object, cfg: CARVEPrepConfig,
               run_scorer) -> tuple[str, dict[str, float | None]]:
    """Allocate a fixed number of post-training runs across the remaining finalists."""
    assert "nofix" in candidates, "the candidate spectrum must contain the no-fix anchor"
    meta = PolicyMeta.of(blob_meta)
    label, task, features = meta.label_column, meta.task_type, meta.feature_columns
    names = list(candidates)
    budget = max(1, int(cfg.probe_seeds)) * len(names)
    runs: dict[str, list[np.ndarray]] = {name: [] for name in names}
    alive = list(names)
    spent, round_index = 0, 0
    while spent < budget and len(alive) > 1:
        for name in list(alive):
            table, weights = candidates[name]
            rows = run_scorer(table, weights, reference_frame, label, task, features, round_index)
            if rows is None:
                alive.remove(name)
                continue
            runs[name].append(np.asarray(rows, dtype=float))
            spent += 1
        if "nofix" not in alive and not runs["nofix"]:
            return "nofix", {}
        round_index += 1
        means = {name: np.mean(np.vstack(runs[name]), axis=0) for name in alive}
        leader = max(alive, key=lambda name: float(means[name].mean()))
        for name in list(alive):
            if name == leader or len(runs[name]) < max(1, int(cfg.adoption_min_runs)):
                continue
            gain, p_beat = paired_bootstrap_gain(means[leader], means[name], cfg.bootstrap_n, cfg.seed)
            if bootstrap_adopt(gain, p_beat, cfg.switch_margin, 0.0, cfg.bootstrap_p_beat):
                alive.remove(name)
    scored = {name: np.mean(np.vstack(rows), axis=0) for name, rows in runs.items() if rows}
    scores: dict[str, float | None] = {name: (round(float(scored[name].mean()), 4) if name in scored else None)
                                       for name in names}
    scores.update({f"{name}|runs": len(rows) for name, rows in runs.items()})
    if "nofix" not in scored:
        return "nofix", scores
    chosen, best_gain = "nofix", 0.0
    p_min = corrected_p_beat(cfg.bootstrap_p_beat, max(len(names) - 1, 1)) if cfg.adoption_multiplicity \
        else cfg.bootstrap_p_beat
    for name in names:
        if name == "nofix" or name not in scored:
            continue
        gain, p_beat = paired_bootstrap_gain(scored[name], scored["nofix"], cfg.bootstrap_n, cfg.seed)
        if bootstrap_adopt(gain, p_beat, cfg.switch_margin, best_gain, p_min):
            chosen, best_gain = name, gain
    return chosen, scores


def _adopt_in_pool(candidates: dict[str, tuple[pd.DataFrame, np.ndarray | None]], label: str,
                   task: str, features: list[str] | None,
                   cfg: CARVEPrepConfig) -> tuple[str, dict[str, float | None]]:
    """Compare candidates by multi-seed validation within the labeled pool."""
    def validation_score(table: pd.DataFrame, weights: np.ndarray | None) -> tuple[float, float]:
        probe = downstream_metric(table, label, task, features, seeds=cfg.validation_seeds,
                                  sample_weight=weights)
        return float(probe["score"]), float(probe["loss"])

    nofix_score, _nofix_loss = validation_score(*candidates["nofix"])
    scores: dict[str, float | None] = {"nofix": round(nofix_score, 4)}
    # Rank qualifying candidates by gain and break ties by lower loss.
    chosen, best_key = "nofix", (0.0, 0.0)
    for name, (table, weights) in candidates.items():
        if name == "nofix":
            continue
        score, loss = validation_score(table, weights)
        scores[name] = round(score, 4)
        gain = score - nofix_score
        if gain <= cfg.switch_margin:
            continue
        key = (gain, -loss)
        if key > best_key:
            chosen, best_key = name, key
    return chosen, scores


MANDATORY_PREFIXES = ("influence", "rho_loss", "carveprep_model", "incumbent")   # Score the proposer variant alongside the shortlist.


RESERVED_SCORE_KEYS = ("n_finetuned", "finetune_seconds")


def candidate_scores_only(scores: dict[str, float | None],
                          names: "list[str] | None" = None) -> dict[str, float | None]:
    """Filter the score dictionary to candidate names."""
    allowed = None if names is None else set(names)
    return {name: value for name, value in scores.items()
            if "|" not in name and name not in RESERVED_SCORE_KEYS
            and (allowed is None or name in allowed)}


def topk_candidates(scores: dict[str, float | None], k: int,
                    names: "list[str] | None" = None) -> list[str]:
    """Combine the top probe scores with NoFix and the required selection policies."""
    assert k >= 0, f"k must be non-negative, got {k}"
    usable = candidate_scores_only(scores, names)
    ranked = sorted(((name, score) for name, score in usable.items()
                     if score is not None and name != "nofix"),
                    key=lambda item: item[1], reverse=True)
    shortlist = [name for name, _ in ranked[:k]]
    # Exclude composites with external repairs from the mandatory selection policies.
    mandatory = [name for name in usable
                 if name.startswith(MANDATORY_PREFIXES) and EXTERNAL_MARK not in name and name not in shortlist]
    return ["nofix"] + shortlist + mandatory


def probe_order(scores: dict[str, float | None], names: list[str], budget: int) -> list[str]:
    """Order candidates by probe score and put unscored candidates last."""
    assert budget >= 0, f"budget must be non-negative, got {budget}"
    ranked = [name for name in topk_candidates(scores, len(names), names) if name != "nofix"]
    unscored = [name for name in names if name != "nofix" and name not in ranked]
    return ["nofix"] + (ranked + unscored)[:budget]


def matched_shortlist(scores: dict[str, float | None], n_finalists: int, names: list[str]) -> list[str]:
    """Choose the smallest top-k shortlist that reaches the finalist count."""
    assert n_finalists >= 1, f"n_finalists must be positive, got {n_finalists}"
    usable = candidate_scores_only(scores, names)
    n_ranked = sum(1 for name, score in usable.items() if score is not None and name != "nofix")
    best = topk_candidates(scores, n_ranked, names)
    for k in range(n_ranked + 1):
        shortlist = topk_candidates(scores, k, names)
        if len(shortlist) >= n_finalists:
            return shortlist[:n_finalists] if len(shortlist) > n_finalists else shortlist
    return best
