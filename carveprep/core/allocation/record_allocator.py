"""Assign a data action and training weight to each record within the budget."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.config import Action, ErrorType, CARVEPrepConfig
from carveprep.utils.contracts import AllocationResult, EvidenceMatrices


def unresolved_structural(evidence: EvidenceMatrices, columns: list[str],
                          fds: list[tuple[str, str]] | None = None) -> np.ndarray:
    """Mark structural violations that lack a validated repair."""
    rhs_names = {rhs for _, rhs in fds} if fds else set()
    is_rhs = np.array([c in rhs_names for c in columns], dtype=bool)
    structural_fd = (np.asarray(evidence.structural_evidence, dtype=float) > 0) & is_rhs[None, :]
    typed_fd = np.asarray(evidence.error_type) == int(ErrorType.FD_VIOLATION)
    return (structural_fd | typed_fd) & ~np.asarray(evidence.gate_passed, dtype=bool)


def label_contradicted(evidence: EvidenceMatrices, n: int) -> np.ndarray:
    """Return the label conflict mask or an all-false mask if absent."""
    if evidence.label_contradicted is None:
        return np.zeros(n, dtype=bool)
    mask = np.asarray(evidence.label_contradicted, dtype=bool).reshape(-1)
    assert mask.size == n, f"label_contradicted has {mask.size} entries for {n} records"
    return mask


def residual_suspicion(evidence: EvidenceMatrices, gated: np.ndarray,
                       unresolved: np.ndarray) -> np.ndarray:
    """Identify suspect cells that remain after applying validated repairs."""
    return (np.asarray(evidence.suspect, dtype=bool) & ~gated) | unresolved


MENUS = {"full": (Action.RETAIN, Action.DOWNWEIGHT, Action.REPAIR, Action.DELETE),
         "delete_only": (Action.RETAIN, Action.DELETE),
         "no_downweight": (Action.RETAIN, Action.REPAIR, Action.DELETE),
         "no_repair": (Action.RETAIN, Action.DOWNWEIGHT, Action.DELETE)}


def menu_allowed(menu: str) -> dict[Action, bool]:
    """Return the actions allowed by the configured menu."""
    assert menu in MENUS, f"unknown action_menu {menu!r}; choices {tuple(MENUS)}"
    return {action: action in MENUS[menu] for action in Action}


def budget_mask(record_score: np.ndarray, cleaning_fraction: float) -> np.ndarray:
    """Select the highest-ranked records up to the rounded-up budget."""
    n = record_score.size
    k = int(np.ceil(cleaning_fraction * n))
    in_budget = np.zeros(n, dtype=bool)
    in_budget[np.argsort(-record_score, kind="stable")[:max(k, 0)]] = True
    return in_budget


def _write_repairs(df: pd.DataFrame, evidence: EvidenceMatrices, repair: np.ndarray) -> pd.DataFrame:
    """Copy of the table with gate-verified candidates written on repair records only."""
    values = df.to_numpy(dtype=object).copy()
    apply_mask = np.asarray(evidence.gate_passed, dtype=bool) & repair[:, None]
    rows, cols = np.where(apply_mask)
    values[rows, cols] = np.asarray(evidence.candidate, dtype=object)[rows, cols]
    return pd.DataFrame(values, index=df.index, columns=df.columns)


def allocate_records(df: pd.DataFrame, evidence: EvidenceMatrices, record_score: np.ndarray,
                     cleaning_fraction: float, cfg: CARVEPrepConfig,
                     fds: list[tuple[str, str]] | None = None,
                     action_values: np.ndarray | None = None) -> AllocationResult:
    """Assign permitted actions and compute the repaired table and sample weights."""
    n, d = df.shape
    score = np.asarray(record_score, dtype=float).reshape(-1)
    assert score.size == n, "record_score must have one entry per record"
    assert evidence.tier.shape == (n, d), "evidence matrices must be aligned with the table"
    assert 0.0 <= cleaning_fraction <= 1.0, "cleaning_fraction is a fraction in [0,1]"

    gated = np.asarray(evidence.gate_passed, dtype=bool)
    n_suspect = evidence.suspect.sum(axis=1)
    n_gated = gated.sum(axis=1)
    unresolved = unresolved_structural(evidence, list(df.columns), fds)
    n_unresolved = unresolved.sum(axis=1)

    contradicted = label_contradicted(evidence, n)
    allow = menu_allowed(cfg.action_menu)

    # Include contradicted labels even when all features pass the checks.
    fed_back = (np.zeros(n, dtype=bool) if evidence.feedback_flag is None
                else np.asarray(evidence.feedback_flag, dtype=bool).reshape(-1))
    act = budget_mask(score, cleaning_fraction) & ((n_suspect > 0) | contradicted | fed_back)
    action = np.full(n, int(Action.RETAIN), dtype=np.int8)
    if action_values is None:
        repair_candidate = (n_gated > 0) & (n_unresolved == 0) & allow[Action.REPAIR]
        delete = act & (contradicted | (~repair_candidate & (n_unresolved >= cfg.delete_min_unresolved)))
        # Apply validated repairs outside the weight-change budget when configured.
        repair = (repair_candidate & ~contradicted if cfg.repair_free_budget
                  else act & ~contradicted & repair_candidate)
        downweight = act & ~repair & ~delete & allow[Action.DOWNWEIGHT]
    else:
        values = np.asarray(action_values, dtype=float).copy()
        assert values.shape == (n, 4), f"action_values must be (n, 4), got {values.shape}"
        # Restrict the maximization to the configured actions.
        for masked in (Action.DOWNWEIGHT, Action.REPAIR):
            if not allow[masked]:
                values[:, int(masked)] = -np.inf
        best = values.argmax(axis=1)
        worth_acting = values.max(axis=1) > 0.0
        chosen = np.where(act & worth_acting, best, int(Action.RETAIN))
        # Fall back to downweighting or retention when a repair has no validated value.
        fallback = int(Action.DOWNWEIGHT) if allow[Action.DOWNWEIGHT] else int(Action.RETAIN)
        chosen = np.where((chosen == int(Action.REPAIR)) & (n_gated == 0), fallback, chosen)
        # Override the selected action for eligible records with contradicted labels.
        chosen = np.where(act & contradicted, int(Action.DELETE), chosen)
        repair = chosen == int(Action.REPAIR)
        delete = chosen == int(Action.DELETE)
        downweight = chosen == int(Action.DOWNWEIGHT)
    action[repair] = int(Action.REPAIR)
    action[delete] = int(Action.DELETE)
    action[downweight] = int(Action.DOWNWEIGHT)

    sample_weight = np.ones(n, dtype=float)
    sample_weight[downweight] = np.clip(1.0 - cfg.downweight_slope * score[downweight], cfg.min_weight, 1.0)
    sample_weight[delete] = 0.0

    # Downweight partially repaired records with residual suspicion.
    partial = (repair & (residual_suspicion(evidence, gated, unresolved).sum(axis=1) > 0)
               if cfg.repair_downweight and allow[Action.DOWNWEIGHT] else np.zeros(n, dtype=bool))
    sample_weight[partial] = np.clip(1.0 - cfg.downweight_slope * score[partial], cfg.min_weight, 1.0)

    repaired = _write_repairs(df, evidence, repair)
    flagged = repaired.astype(str).to_numpy() != df.astype(str).to_numpy()
    return AllocationResult(action=action, sample_weight=sample_weight, repaired=repaired,
                            record_score=score, evidence=evidence,
                            chosen_policy=f"carveprep@{cleaning_fraction}", flagged=flagged,
                            n_repair_downweighted=int(partial.sum()))
