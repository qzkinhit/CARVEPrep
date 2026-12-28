"""Build candidate tables and sample weights for the adoption comparison."""
from __future__ import annotations

from carveprep.utils.numeric_canon import safe_to_numeric

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from carveprep.config import Action, CARVEPrepConfig
from carveprep.core.allocation.record_allocator import allocate_records, menu_allowed
from carveprep.utils.contracts import EvidenceMatrices
from carveprep.utils.encoding import ordinal_encode
from carveprep.utils.robust_stats import despike_series


@dataclass(frozen=True)
class PolicyMeta:
    """Dataset metadata for candidate policies."""
    label_column: str | None
    task_type: str | None
    feature_columns: list[str] | None
    is_timeseries: bool

    @staticmethod
    def of(blob_meta: object) -> "PolicyMeta":
        """Read policy metadata from a dataset object or dictionary."""
        read = blob_meta.get if isinstance(blob_meta, dict) else (lambda k, d=None: getattr(blob_meta, k, d))
        return PolicyMeta(read("label_column"), read("task_type"),
                          read("feature_columns"), bool(read("is_timeseries", False)))

    def features(self, df: pd.DataFrame) -> list[str]:
        """Feature columns present in ``df``, label excluded."""
        wanted = self.feature_columns or list(df.columns)
        return [c for c in wanted if c in df.columns and c != self.label_column]


def _fill_interp(dirty: pd.DataFrame, columns: list[str], cfg: CARVEPrepConfig) -> pd.DataFrame:
    """Remove spikes and fill gaps in numeric sensor channels."""
    df = dirty.copy()
    for col in columns:
        if int(safe_to_numeric(df[col], errors="coerce").notna().sum()) == 0:
            continue                      # Skip channels without numeric values.
        filled, _ = despike_series(df[col], cfg.robust_z, cfg.mad_scale, cfg.min_ts_points)
        df[col] = filled.ffill().bfill()
    return df


def _roll_median(dirty: pd.DataFrame, columns: list[str], window: int = 5) -> pd.DataFrame:
    """Smooth each numeric channel with a centered rolling median."""
    df = dirty.copy()
    for col in columns:
        series = safe_to_numeric(df[col], errors="coerce")
        if int(series.notna().sum()) == 0:
            continue
        df[col] = series.rolling(window, center=True, min_periods=1).median()
    return df


def _ewma(dirty: pd.DataFrame, columns: list[str], alpha: float = 0.3) -> pd.DataFrame:
    """Exponentially weighted smoothing, the causal counterpart of the rolling median."""
    df = dirty.copy()
    for col in columns:
        series = safe_to_numeric(df[col], errors="coerce")
        if int(series.notna().sum()) == 0:
            continue
        df[col] = series.ewm(alpha=alpha).mean()
    return df


def _keep_weights(order_score: np.ndarray, keep_frac: float) -> np.ndarray:
    """Weight 1 for the top ``keep_frac`` of the score, weight 0 (delete) for the rest."""
    n = order_score.size
    keep = np.zeros(n, dtype=float)
    keep[np.argsort(order_score)[::-1][:max(1, int(round(keep_frac * n)))]] = 1.0
    return keep


def coverage_weights(dirty: pd.DataFrame, meta: PolicyMeta, keep_frac: float,
                     seed: int) -> np.ndarray | None:
    """Farthest-point coverage selection: keep a geometrically spread subset, delete the rest."""
    n = len(dirty)
    k = max(1, int(round(keep_frac * n)))
    if k >= n:
        return None
    features = meta.features(dirty)
    if not features:
        return None
    X = StandardScaler().fit_transform(ordinal_encode(dirty[features].astype(str))[0])
    rng = np.random.RandomState(seed)
    centers = [int(rng.randint(n))]
    distance = np.linalg.norm(X - X[centers[0]], axis=1)
    while len(centers) < k:
        nxt = int(np.argmax(distance))
        centers.append(nxt)
        distance = np.minimum(distance, np.linalg.norm(X - X[nxt], axis=1))
    weights = np.zeros(n, dtype=float)
    weights[np.asarray(centers)] = 1.0
    return weights


def quality_weights(dirty: pd.DataFrame, meta: PolicyMeta, keep_frac: float,
                    reference_frame: pd.DataFrame | None, seed: int) -> np.ndarray | None:
    """Retain records by predictive fit using the reference frame or in-pool predictions."""
    n = len(dirty)
    if max(1, int(round(keep_frac * n))) >= n or meta.label_column is None:
        return None
    label = meta.label_column
    if label not in dirty.columns:
        return None
    features = meta.features(dirty)
    if not features:
        return None
    if reference_frame is not None and label in reference_frame.columns:
        features = [f for f in features if f in reference_frame.columns]
        if not features:
            return None
        Xp, Xr = ordinal_encode(dirty[features].astype(str), reference_frame[features].astype(str))
        if meta.task_type == "regression":
            y_ref = safe_to_numeric(reference_frame[label], errors="coerce").fillna(0.0).to_numpy()
            y_pool = safe_to_numeric(dirty[label], errors="coerce").fillna(0.0).to_numpy()
            score = -np.abs(y_pool - LinearRegression().fit(Xr, y_ref).predict(Xp))
        else:
            y_ref = reference_frame[label].astype(str).to_numpy()
            if len(set(y_ref)) < 2:
                return None
            score = _loglik_of_labels(LogisticRegression(max_iter=200).fit(Xr, y_ref),
                                      Xp, dirty[label].astype(str).to_numpy())
            if score is None:
                return None
    else:
        y_pool = dirty[label].astype(str).to_numpy()
        codes = pd.factorize(y_pool)[0]
        if meta.task_type == "regression" or len(set(y_pool)) < 2 or int(np.bincount(codes).min()) < 3:
            return None
        Xp = ordinal_encode(dirty[features].astype(str))[0]
        proba = cross_val_predict(LogisticRegression(max_iter=200, random_state=seed), Xp, y_pool,
                                  cv=3, method="predict_proba")
        classes = sorted(set(y_pool))
        column = np.array([classes.index(v) for v in y_pool])
        score = np.log(np.maximum(proba[np.arange(n), column], 1e-12))
    return _keep_weights(score, keep_frac)


def _loglik_of_labels(model: LogisticRegression, X: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Return observed-label log probabilities with median scores for unseen classes."""
    classes = list(model.classes_)
    proba = model.predict_proba(X)
    column = np.array([classes.index(v) if v in classes else -1 for v in y])
    seen = column >= 0
    if not seen.any():
        return None                       # The pool and reference set have disjoint labels.
    score = np.full(len(y), np.nan)
    score[seen] = np.log(np.maximum(proba[np.arange(len(y))[seen], column[seen]], 1e-12))
    return np.where(seen, score, float(np.nanmedian(score)))


def repairall_policy(dirty: pd.DataFrame,
                     evidence: EvidenceMatrices) -> tuple[pd.DataFrame, None]:
    """Apply every validated repair with unit sample weights."""
    repaired = dirty.astype(object).copy()
    for r, c in np.argwhere(np.asarray(evidence.gate_passed, dtype=bool)):
        repaired.iat[int(r), int(c)] = evidence.candidate[int(r), int(c)]
    return repaired, None


def deleteall_policy(dirty: pd.DataFrame, evidence: EvidenceMatrices) -> tuple[pd.DataFrame, np.ndarray]:
    """Set the weight of each suspect record to zero."""
    return dirty, (~np.asarray(evidence.suspect, dtype=bool).any(axis=1)).astype(float)


def downweightall_policy(dirty: pd.DataFrame, evidence: EvidenceMatrices,
                         cfg: CARVEPrepConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """Assign the minimum weight to each suspect record."""
    suspect = np.asarray(evidence.suspect, dtype=bool).any(axis=1)
    return dirty, np.where(suspect, cfg.min_weight, 1.0)


def influence_delete_weights(dirty: pd.DataFrame, meta: PolicyMeta, reference_frame: pd.DataFrame,
                             fraction: float, seed: int, _return_score: bool = False) -> np.ndarray | None:
    """Zero the weights of records with the lowest reference label likelihoods."""
    from benchmark.Methods.selection.scorers import Pool, Reference, _reference_own_label_logprob
    from benchmark.Methods.selection.selection import _standardize

    label = meta.label_column
    if label is None or label not in dirty.columns or label not in reference_frame.columns:
        return None
    if meta.task_type == "regression":
        return None
    features = [f for f in meta.features(dirty) if f in reference_frame.columns]
    if not features:
        return None
    n = len(dirty)
    n_delete = int(np.ceil(fraction * n))
    if n_delete <= 0 or n_delete >= n:
        return None
    pool_X, reference_X = _standardize(*ordinal_encode(dirty[features].astype(str),
                                                       reference_frame[features].astype(str)))
    codes, _ = pd.factorize(pd.concat([dirty[label].astype(str),
                                       reference_frame[label].astype(str)], ignore_index=True))
    score = _reference_own_label_logprob(Pool(X=pool_X), codes[:n],
                                         Reference(X=reference_X, y=codes[n:]), seed)
    if _return_score:
        return np.asarray(score, dtype=float)
    weights = np.zeros(n, dtype=float)
    weights[np.argsort(-np.asarray(score, dtype=float), kind="stable")[:n - n_delete]] = 1.0
    return weights


def _repair_retained(dirty: pd.DataFrame, evidence: EvidenceMatrices,
                     weights: np.ndarray) -> pd.DataFrame:
    """Apply validated repairs to records with positive weights."""
    repaired = dirty.astype(object).copy()
    retained = np.asarray(weights, dtype=float) > 0.0
    for r, c in np.argwhere(np.asarray(evidence.gate_passed, dtype=bool)):
        if retained[int(r)]:
            repaired.iat[int(r), int(c)] = evidence.candidate[int(r), int(c)]
    return repaired


def rho_loss_delete_weights(dirty: pd.DataFrame, meta: PolicyMeta, reference_frame: pd.DataFrame,
                            fraction: float, seed: int, _return_score: bool = False) -> np.ndarray | None:
    """Zero the weights of records with the lowest reducible holdout losses."""
    from benchmark.Methods.selection.scorers import Pool, Reference, score_rho_loss
    from benchmark.Methods.selection.selection import _standardize, probe_probabilities

    label = meta.label_column
    if label is None or label not in dirty.columns or label not in reference_frame.columns:
        return None
    if meta.task_type == "regression":
        return None
    features = [f for f in meta.features(dirty) if f in reference_frame.columns]
    if not features:
        return None
    n = len(dirty)
    n_delete = int(np.ceil(fraction * n))
    if n_delete <= 0 or n_delete >= n:
        return None
    pool_X, reference_X = _standardize(*ordinal_encode(dirty[features].astype(str),
                                                       reference_frame[features].astype(str)))
    codes, _ = pd.factorize(pd.concat([dirty[label].astype(str),
                                       reference_frame[label].astype(str)], ignore_index=True))
    pool_y, reference_y = codes[:n], codes[n:]
    if np.unique(pool_y).size < 2:
        return None
    proba, _note = probe_probabilities(pool_X, pool_y, int(codes.max()) + 1, seed)
    score = score_rho_loss(Pool(X=pool_X), pool_y, proba, Reference(X=reference_X, y=reference_y),
                           seed, n - n_delete)
    if _return_score:
        return np.asarray(score, dtype=float)
    weights = np.zeros(n, dtype=float)
    weights[np.argsort(-np.asarray(score, dtype=float), kind="stable")[:n - n_delete]] = 1.0
    return weights


SELECTION_POLICIES = (("influence", influence_delete_weights), ("rho_loss", rho_loss_delete_weights))


def _model_repairs(table: pd.DataFrame, weights: np.ndarray, evidence: EvidenceMatrices,
                   cfg: CARVEPrepConfig) -> pd.DataFrame | None:
    """Apply eligible model proposals to suspect cells without validated repairs."""
    threshold = cfg.model_repair_confidence if evidence.model_threshold is None else evidence.model_threshold
    if not np.isfinite(threshold):
        return None
    unverified = np.asarray(evidence.suspect, dtype=bool) & ~np.asarray(evidence.gate_passed, dtype=bool)
    confident = np.asarray(evidence.model_confidence, dtype=float) >= threshold
    retained = np.asarray(weights, dtype=float) > 0.0
    mask = unverified & confident & retained[:, None]
    if not mask.any():
        return None
    values = table.to_numpy(dtype=object).copy()
    rows, cols = np.where(mask)
    values[rows, cols] = np.asarray(evidence.model_candidate, dtype=object)[rows, cols]
    return pd.DataFrame(values, index=table.index, columns=table.columns)


def _selection_candidates(candidates: dict, dirty_df: pd.DataFrame, meta: PolicyMeta,
                          cfg: CARVEPrepConfig, reference_frame: pd.DataFrame | None,
                          evidence: EvidenceMatrices) -> None:
    """Add each published selection policy and its gate-verified repair variant at the largest f."""
    if reference_frame is None:
        return
    fraction = max(cfg.cleaning_fractions)
    for name, policy in SELECTION_POLICIES:
        weights = policy(dirty_df, meta, reference_frame, fraction, cfg.seed)
        if weights is None:
            continue
        candidates[f"{name}@{fraction}"] = (dirty_df, weights)
        if menu_allowed(cfg.action_menu)[Action.REPAIR]:
            candidates[f"{name}_repair@{fraction}"] = (_repair_retained(dirty_df, evidence, weights),
                                                       weights.copy())


def _smoothing_candidates(candidates: dict, dirty_df: pd.DataFrame, meta: PolicyMeta,
                          cfg: CARVEPrepConfig) -> None:
    """Add three smoothing policies for sequential classification."""
    if not (meta.is_timeseries and meta.task_type != "regression"):
        return
    columns = meta.features(dirty_df)
    candidates["fillinterp"] = (_fill_interp(dirty_df, columns, cfg), None)
    candidates["rollmed5"] = (_roll_median(dirty_df, columns, 5), None)
    candidates["ewma0.3"] = (_ewma(dirty_df, columns, 0.3), None)


def _anchor_spectrum(candidates: dict, dirty_df: pd.DataFrame, fds, cfg: CARVEPrepConfig,
                     evidence: EvidenceMatrices, record_score: np.ndarray, meta: PolicyMeta,
                     reference_frame: pd.DataFrame | None) -> dict:
    """Build the anchor policies and fraction-specific allocations."""
    allow = menu_allowed(cfg.action_menu)
    extra = dict(cfg.extra.get("extra_candidates") or {})
    if "incumbent" in extra:
        candidates["incumbent"] = extra.pop("incumbent")
    if allow[Action.REPAIR]:
        candidates["repairall"] = repairall_policy(dirty_df, evidence)
    candidates["deleteall"] = deleteall_policy(dirty_df, evidence)
    if allow[Action.DOWNWEIGHT]:
        candidates["downweightall"] = downweightall_policy(dirty_df, evidence, cfg)
    for fraction in cfg.cleaning_fractions:
        allocation = allocate_records(dirty_df, evidence, record_score, fraction, cfg, fds,
                                      cfg.extra.get("action_values"))
        candidates[f"carveprep@{fraction}"] = (allocation.repaired, allocation.sample_weight)
        if cfg.model_repair and evidence.model_candidate is not None and allow[Action.REPAIR]:
            proposed = _model_repairs(allocation.repaired, allocation.sample_weight, evidence, cfg)
            if proposed is not None:
                candidates[f"carveprep_model@{fraction}"] = (proposed, allocation.sample_weight.copy())
    if evidence.record_prior is not None:
        prior = np.asarray(evidence.record_prior, dtype=float).reshape(-1)
        fraction = max(cfg.cleaning_fractions)
        top = np.argsort(-prior, kind="stable")[:int(np.ceil(fraction * len(prior)))]
        deleted = np.ones(len(prior)); deleted[top] = 0.0
        candidates[f"prior_delete@{fraction}"] = (dirty_df, deleted)
        if allow[Action.DOWNWEIGHT] and cfg.prior_downweight_candidate:
            # Use the prior score to downweight the records selected for deletion.
            downweighted = np.ones(len(prior))
            downweighted[top] = np.clip(1.0 - cfg.downweight_slope * prior[top], cfg.min_weight, 1.0)
            candidates[f"prior_downweight@{fraction}"] = (dirty_df, downweighted)
    _selection_candidates(candidates, dirty_df, meta, cfg, reference_frame, evidence)
    if cfg.ts_candidates:
        _smoothing_candidates(candidates, dirty_df, meta, cfg)
    # Add the supplied baseline tables to the comparison.
    for name, pair in extra.items():
        candidates[name] = pair
    if cfg.candidate_pool != "main":
        candidates = apply_candidate_pool(candidates, dirty_df, meta, cfg, reference_frame, evidence)
    if cfg.external_repair_sources:
        candidates = {**candidates, **external_repair_candidates(candidates, dirty_df, meta, cfg, record_score)}
    return candidates


# Candidate pools
CANDIDATE_POOLS = ("main", "within_budget", "existing_only", "baselines_only", "baselines_grid", "union")
ABSORBED_PREFIXES = ("bl_", "blg_")        # Names of the imported baselines and grid points.


def intervened_records(dirty_df: pd.DataFrame, table: pd.DataFrame, weights) -> int | None:
    """Mark records with a changed cell or a weight below one."""
    if len(table) != len(dirty_df):
        return None
    changed = (table.astype(str).to_numpy() != dirty_df.astype(str).to_numpy()).any(axis=1)
    w = np.ones(len(dirty_df)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    return int((changed | (w < 1.0)).sum())


def capped_repair_candidate(dirty_df: pd.DataFrame, evidence: EvidenceMatrices, score: np.ndarray,
                            fraction: float) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Apply deletions and then repair retained records within the remaining budget."""
    n = len(dirty_df)
    budget = int(np.ceil(fraction * n))
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")[::-1]   # Order records by deletion priority.
    gated = np.asarray(evidence.gate_passed, dtype=bool)
    has_repair = gated.any(axis=1)
    uncapped_deleted = set(order[:budget].tolist())
    n_repairable = int(sum(1 for i in np.flatnonzero(has_repair) if int(i) not in uncapped_deleted))
    d = int(round(budget * budget / max(budget + n_repairable, 1)))
    weights = np.ones(n, dtype=float)
    weights[order[:d]] = 0.0
    repaired = dirty_df.astype(object).copy()
    left = budget - d
    n_rep = 0
    for i in order[d:]:
        if left <= 0:
            break
        i = int(i)
        if not has_repair[i]:
            continue
        for c in np.flatnonzero(gated[i]):
            repaired.iat[i, int(c)] = evidence.candidate[i, int(c)]
        left -= 1
        n_rep += 1
    return repaired, weights, {"budget": budget, "deleted": d, "repaired": n_rep,
                               "uncapped_repairable": n_repairable}


def apply_candidate_pool(candidates: dict, dirty_df: pd.DataFrame, meta: PolicyMeta, cfg: CARVEPrepConfig,
                         reference_frame: pd.DataFrame | None, evidence: EvidenceMatrices) -> dict:
    """Select the configured policy pool and record its membership."""
    pool = cfg.candidate_pool
    assert pool in CANDIDATE_POOLS, f"unknown candidate_pool {pool!r}; choices {CANDIDATE_POOLS}"
    report = cfg.extra.get("pool_report") if isinstance(cfg.extra.get("pool_report"), dict) else {}
    absorbed = [name for name in candidates if name.startswith(ABSORBED_PREFIXES)]
    out: dict = {}
    if pool == "within_budget":
        fraction = max(cfg.cleaning_fractions)
        budget = int(np.ceil(fraction * len(dirty_df)))
        dropped, counts = {}, {}
        for name, (table, weights) in candidates.items():
            k = intervened_records(dirty_df, table, weights)
            counts[name] = k
            if k is None or k > budget:
                dropped[name] = k
                continue
            out[name] = (table, weights)
        capped = {}
        if reference_frame is not None:
            for name, policy in SELECTION_POLICIES:
                score = policy(dirty_df, meta, reference_frame, fraction, cfg.seed, _return_score=True)
                if score is None:
                    continue
                table, weights, detail = capped_repair_candidate(dirty_df, evidence, score, fraction)
                key = f"{name}_repair_capped@{fraction}"
                out[key] = (table, weights)
                counts[key] = intervened_records(dirty_df, table, weights)
                capped[key] = detail
        report.update(pool=pool, budget=budget, dropped=dropped, intervened=counts, capped=capped)
    elif pool == "existing_only":
        out = {name: pair for name, pair in candidates.items()
               if not name.startswith(("carveprep@", "carveprep_model@"))}
        report.update(pool=pool, dropped=[n for n in candidates if n not in out])
    elif pool in ("baselines_only", "baselines_grid"):
        keep_prefixes = ABSORBED_PREFIXES if pool == "baselines_grid" else ("bl_",)
        out = {name: pair for name, pair in candidates.items()
               if name == "nofix" or name.startswith(keep_prefixes)}
        report.update(pool=pool, kept=list(out))
    elif pool == "union":
        out = {name: pair for name, pair in candidates.items() if not name.startswith("blg_")}
        report.update(pool=pool, absorbed=[n for n in out if n.startswith("bl_")])
    else:
        out = dict(candidates)
    assert "nofix" in out, "every pool keeps the no-fix anchor"
    report["n_candidates"] = len(out)
    report["absorbed_available"] = absorbed
    return out


# External repairs
EXTERNAL_MARK = "_ext"                     # substring of every composed candidate name
ALIGNMENT_MARGIN = 0.05                    # minimum excess of the cell agreement over the one-record shift


def external_sources(value: str) -> tuple[str, ...]:
    """Parse the external table names separated by '+'."""
    return tuple(part for part in str(value or "").split("+") if part)


def external_changes(dirty_df: pd.DataFrame, table: pd.DataFrame, weights: np.ndarray | None,
                     label: str | None) -> tuple[np.ndarray, dict]:
    """Mark feature changes in the records retained by the external method."""
    if len(table) != len(dirty_df):
        raise ValueError(f"external table has {len(table)} records against {len(dirty_df)}")
    if list(table.columns) != list(dirty_df.columns):
        raise ValueError("external table has a different column list than the dirty table")
    ours = dirty_df.astype(str).to_numpy()
    theirs = table.astype(str).to_numpy()
    feature = np.array([name != label for name in dirty_df.columns], dtype=bool)
    if label is not None and label in dirty_df.columns:
        position = list(dirty_df.columns).index(label)
        label_mismatch = int((ours[:, position] != theirs[:, position]).sum())
        if label_mismatch:
            raise ValueError(f"external table differs from the dirty table on {label_mismatch} labels")
    agreement = float((ours[:, feature] == theirs[:, feature]).mean())
    shifted = float((ours[:, feature] == np.roll(theirs, 1, axis=0)[:, feature]).mean())
    if len(table) > 1 and agreement - shifted <= ALIGNMENT_MARGIN:
        raise ValueError(f"external table is not row-aligned: agreement {agreement:.4f}, shifted {shifted:.4f}")
    w = np.ones(len(table)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    changed = ours != theirs
    changed[:, ~feature] = False
    changed[w <= 0.0, :] = False
    return changed, {"cells_changed": int(changed.sum()), "records_changed": int(changed.any(axis=1).sum()),
                     "records_deleted_by_source": int((w <= 0.0).sum()), "agreement": round(agreement, 4),
                     "agreement_shifted": round(shifted, 4)}


def compose_external(dirty_df: pd.DataFrame, table: pd.DataFrame, changed: np.ndarray, deleted: np.ndarray,
                     repair: np.ndarray | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Weight zero on ``deleted``, and the external values on the other records or on ``repair`` when given."""
    keep = ~deleted if repair is None else (repair & ~deleted)
    mask = changed & keep[:, None]
    values = dirty_df.astype(object).to_numpy(copy=True)
    values[mask] = table.astype(object).to_numpy()[mask]
    composed = pd.DataFrame(values, index=dirty_df.index, columns=dirty_df.columns)
    weights = np.ones(len(dirty_df), dtype=float)
    weights[deleted] = 0.0
    return composed, weights


def external_budgeted_sets(deleted: np.ndarray, changed: np.ndarray, record_score: np.ndarray,
                           fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Allocate the shared budget to deletions first and repairs second."""
    n = len(deleted)
    budget = int(np.ceil(fraction * n))
    score = np.asarray(record_score, dtype=float).reshape(-1)
    positions = np.flatnonzero(deleted)
    kept_deleted = np.zeros(n, dtype=bool)
    kept_deleted[positions[np.lexsort((positions, -score[positions]))][:budget]] = True
    counts = changed.sum(axis=1)
    open_records = np.flatnonzero((counts > 0) & ~kept_deleted)
    order = open_records[np.lexsort((open_records, -score[open_records], -counts[open_records]))]
    repair = np.zeros(n, dtype=bool)
    repair[order[:budget - int(kept_deleted.sum())]] = True
    return kept_deleted, repair


def capped_external_candidates(candidates: dict, dirty_df: pd.DataFrame, meta: PolicyMeta, cfg: CARVEPrepConfig,
                               record_score: np.ndarray) -> dict:
    """Combine each deletion set with external repairs up to the overall record cap."""
    assert cfg.candidate_pool == "within_budget", "external_repair_capped requires candidate_pool='within_budget'"
    tables = cfg.extra.get("external_repair_tables") or {}
    report = cfg.extra.get("pool_report") if isinstance(cfg.extra.get("pool_report"), dict) else {}
    top = max(cfg.cleaning_fractions)
    budget = int(np.ceil(top * len(dirty_df)))
    out: dict = {}
    detail: dict = {}
    sources: dict = {}
    for source in external_sources(cfg.external_repair_sources):
        if source not in tables:
            raise ValueError(f"no aligned table for external source {source!r}")
        table, weights = tables[source]
        changed, sources[source] = external_changes(dirty_df, table, weights, meta.label_column)
        for fraction in cfg.cleaning_fractions:
            base = candidates.get(f"carveprep@{fraction}")
            if fraction >= top or base is None:
                continue
            deleted = np.asarray(base[1], dtype=float).reshape(-1) <= 0.0
            kept, repair = external_budgeted_sets(deleted, changed, record_score, top)
            if not np.array_equal(kept, deleted):
                raise ValueError(f"carveprep@{fraction} deletes {int(deleted.sum())} records above the cap {budget}")
            name = f"carveprep_extc_{source}@{fraction}"
            pair = compose_external(dirty_df, table, changed, kept, repair)
            intervened = intervened_records(dirty_df, pair[0], pair[1])
            if intervened is None or intervened > budget:
                raise ValueError(f"{name} acts on {intervened} records above the cap {budget}")
            out[name] = pair
            detail[name] = {"deleted": int(kept.sum()), "repaired": int(repair.sum()), "intervened": intervened,
                            "budget": budget}
    report["external"] = {"sources": sources, "candidates": detail}
    report["n_candidates"] = len(candidates) + len(out)
    return out


def external_repair_candidates(candidates: dict, dirty_df: pd.DataFrame, meta: PolicyMeta, cfg: CARVEPrepConfig,
                               record_score: np.ndarray) -> dict:
    """Compose external repairs with CARVEPrep and selection policies."""
    if cfg.external_repair_capped:
        return capped_external_candidates(candidates, dirty_df, meta, cfg, record_score)
    assert cfg.candidate_pool == "union", "external_repair_sources requires candidate_pool='union'"
    tables = cfg.extra.get("external_repair_tables") or {}
    report = cfg.extra.get("pool_report") if isinstance(cfg.extra.get("pool_report"), dict) else {}
    out: dict = {}
    detail: dict = {}

    def add(name: str, pair: tuple[pd.DataFrame, np.ndarray], budget: int | None) -> None:
        out[name] = pair
        detail[name] = {"deleted": int((pair[1] <= 0.0).sum()),
                        "intervened": intervened_records(dirty_df, pair[0], pair[1]), "budget": budget}

    n = len(dirty_df)
    sources: dict = {}
    for source in external_sources(cfg.external_repair_sources):
        if source not in tables:
            raise ValueError(f"no aligned table for external source {source!r}")
        table, weights = tables[source]
        changed, sources[source] = external_changes(dirty_df, table, weights, meta.label_column)
        for fraction in cfg.cleaning_fractions:
            base = candidates.get(f"carveprep@{fraction}")
            if base is None:
                continue
            deleted = np.asarray(base[1], dtype=float).reshape(-1) <= 0.0
            add(f"carveprep_ext_{source}@{fraction}", compose_external(dirty_df, table, changed, deleted), None)
            cut, repair = external_budgeted_sets(deleted, changed, record_score, fraction)
            add(f"carveprep_extb_{source}@{fraction}", compose_external(dirty_df, table, changed, cut, repair),
                int(np.ceil(fraction * n)))
        top = max(cfg.cleaning_fractions)
        for policy, _ in SELECTION_POLICIES:
            base = candidates.get(f"{policy}@{top}")
            if base is None:
                continue
            deleted = np.asarray(base[1], dtype=float).reshape(-1) <= 0.0
            add(f"{policy}_ext_{source}@{top}", compose_external(dirty_df, table, changed, deleted), None)
    report["external"] = {"sources": sources, "candidates": detail}
    report["n_candidates"] = len(candidates) + len(out)
    return out


def build_candidates(dirty_df: pd.DataFrame, fds: list[tuple[str, str]], blob_meta: object,
                     cfg: CARVEPrepConfig, reference_frame: pd.DataFrame | None,
                     evidence: EvidenceMatrices,
                     record_score: np.ndarray) -> dict[str, tuple[pd.DataFrame, np.ndarray | None]]:
    """Build the candidate policies for a table and its evidence."""
    meta = PolicyMeta.of(blob_meta)
    candidates: dict[str, tuple[pd.DataFrame, np.ndarray | None]] = {"nofix": (dirty_df, None)}
    if cfg.candidate_spectrum == "anchors":
        return _anchor_spectrum(candidates, dirty_df, fds, cfg, evidence, record_score, meta,
                                reference_frame)
    for keep in cfg.select_keep_fractions:
        weights = quality_weights(dirty_df, meta, keep, reference_frame, cfg.seed)
        if weights is not None:
            candidates[f"select_q@{keep}"] = (dirty_df, weights)
    coverage = coverage_weights(dirty_df, meta, cfg.kcenter_keep_fraction, cfg.seed)
    if coverage is not None:
        candidates[f"select_cov@{cfg.kcenter_keep_fraction}"] = (dirty_df, coverage)
    for fraction in cfg.cleaning_fractions:
        allocation = allocate_records(dirty_df, evidence, record_score, fraction, cfg, fds,
                                      cfg.extra.get("action_values"))
        candidates[f"carveprep@{fraction}"] = (allocation.repaired, allocation.sample_weight)
    candidates["repairall"] = repairall_policy(dirty_df, evidence)
    candidates["deleteall"] = deleteall_policy(dirty_df, evidence)
    # Rank single-signal allocations by the record prior.
    if evidence.record_prior is not None:
        prior = np.asarray(evidence.record_prior, dtype=float).reshape(-1)
        for fraction in cfg.cleaning_fractions:
            top = np.argsort(-prior, kind="stable")[:int(np.ceil(fraction * len(prior)))]
            deleted = np.ones(len(prior)); deleted[top] = 0.0
            downweighted = np.ones(len(prior)); downweighted[top] = cfg.min_weight
            candidates[f"prior_delete@{fraction}"] = (dirty_df, deleted)
            candidates[f"prior_downweight@{fraction}"] = (dirty_df, downweighted)
    _smoothing_candidates(candidates, dirty_df, meta, cfg)
    # Include the supplied baseline tables in the adoption comparison.
    for name, pair in (cfg.extra.get("extra_candidates") or {}).items():
        candidates[name] = pair
    return candidates
