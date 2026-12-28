"""Score sampled allocations and record their candidate quality measures."""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from carveprep.config import Action, CARVEPrepConfig
from carveprep.core.allocation.record_allocator import unresolved_structural
from carveprep.core.evidence.typed_channels import collect_evidence
from carveprep.utils.encoding import ordinal_encode
from posttrain.tabpfn_lane.common import (build_split, error_spec, inject_training)
from posttrain.tabpfn_lane.driver_io import (RowSink, add_common_args, build_config, failed_row,
                                             load_blob, make_adapter)

AXES = ("cell_purity", "label_purity", "residual_error_mass", "residual_error_mass_all",
        "witness_reach", "sample_retention", "variance_retention", "ess_ratio", "class_balance",
        "retained_signal", "prior_mass_retained", "harm_removed", "collateral",
        "signal_kept", "harm_kept")
EXTREMES = ("nofix", "repairall", "deleteall", "downweightall")
FIELDS = ("dataset", "seed", "rho", "stage", "sample", "strategy", "accuracy", "n_kept",
          *AXES, "wall_seconds", "status", "error")
KEYS = ("dataset", "seed", "rho", "stage", "sample")
ANCHOR_SEPARATION = 1e-6   # two anchors closer than this on a pair of axes are one point


def _weighted_share(mask: np.ndarray, weight: np.ndarray) -> float:
    """Weighted share of True cells over the weighted cell count."""
    total = float(weight.sum()) * mask.shape[1]
    return 0.0 if total <= 0 else float((mask * weight[:, None]).sum() / total)


def axis_values(table: pd.DataFrame, weight: np.ndarray, clean: pd.DataFrame, label: str,
                features: list[str], evidence, directed: np.ndarray,
                reducible: np.ndarray, prior: np.ndarray,
                dirty_correct: np.ndarray | None = None) -> dict[str, float]:
    """Compute quality measures for one allocation relative to the source training records."""
    correct = table.astype(str).to_numpy() == clean.astype(str).to_numpy()
    label_pos = list(table.columns).index(label)
    feature_pos = [list(table.columns).index(f) for f in features]
    all_pos = feature_pos + [label_pos]
    n = len(table)
    kept = weight > 0
    values = {
        "cell_purity": _weighted_share(correct[:, feature_pos], weight),
        "label_purity": float((correct[:, label_pos] * weight).sum() / max(weight.sum(), 1e-9)),
        "residual_error_mass": float(((~correct[:, feature_pos]) * weight[:, None]).sum() / max(n * len(features), 1)),
        "residual_error_mass_all": float(((~correct[:, all_pos]) * weight[:, None]).sum() / max(n * len(all_pos), 1)),
        "witness_reach": float((directed & (weight < 1.0)).sum() / max(directed.sum(), 1)),
        "sample_retention": float(weight.sum() / n),
        "ess_ratio": float(weight.sum() ** 2 / max((weight ** 2).sum(), 1e-9) / n),
        "retained_signal": float((weight * reducible).sum() / max(reducible.sum(), 1e-9)),
        "prior_mass_retained": float((weight * prior).sum() / max(prior.sum(), 1e-9)),
    }
    encoded = ordinal_encode(table[features].astype(str))[0]
    base = encoded.var(axis=0)
    if kept.sum() >= 2:
        mean = np.average(encoded[kept], axis=0, weights=weight[kept])
        var = np.average((encoded[kept] - mean) ** 2, axis=0, weights=weight[kept])
        ratio = np.divide(var, base, out=np.ones_like(base), where=base > 1e-12)
        values["variance_retention"] = float(np.clip(ratio, 0.0, 3.0).mean())
    else:
        values["variance_retention"] = 0.0
    classes = table[label].astype(str)
    clean_share = clean[label].astype(str).value_counts(normalize=True)
    kept_share = classes[kept].value_counts(normalize=True) if kept.sum() else clean_share * 0
    aligned = clean_share.index.union(kept_share.index)
    p = clean_share.reindex(aligned).fillna(0.0).to_numpy() + 1e-9
    q = kept_share.reindex(aligned).fillna(0.0).to_numpy() + 1e-9
    values["class_balance"] = float(1.0 - 0.5 * np.abs(p - q).sum())

    was_dirty = ~dirty_correct.all(axis=1) if dirty_correct is not None else ~correct.all(axis=1)
    still_dirty = ~correct.all(axis=1)
    n_dirty, n_clean_records = int(was_dirty.sum()), int((~was_dirty).sum())
    neutralised = np.where(was_dirty, 1.0 - weight * still_dirty, 0.0)
    values["harm_removed"] = float(neutralised.sum() / max(n_dirty, 1))
    values["harm_kept"] = float((weight * was_dirty * still_dirty).sum() / max(n_dirty, 1))
    values["collateral"] = float(((1.0 - weight) * (~was_dirty)).sum() / max(n_clean_records, 1))
    values["signal_kept"] = float((weight * (~was_dirty)).sum() / max(n_clean_records, 1))
    return values


def apply_allocation(dirty: pd.DataFrame, actions: np.ndarray, suspects: np.ndarray,
                     evidence, cfg: CARVEPrepConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """Execute one sampled action vector over the suspect records."""
    table = dirty.astype(object).copy()
    weight = np.ones(len(dirty))
    gated = np.asarray(evidence.gate_passed, dtype=bool)
    for position, record in enumerate(suspects):
        action = int(actions[position])
        if action == int(Action.DELETE):
            weight[record] = 0.0
        elif action == int(Action.DOWNWEIGHT):
            weight[record] = cfg.min_weight
        elif action == int(Action.REPAIR):
            for column in np.flatnonzero(gated[record]):
                candidate = evidence.candidate[record, column]
                if candidate is not None:
                    table.iat[record, column] = candidate
    return table, weight


def extreme_actions(name: str, size: int) -> np.ndarray:
    """The action vector of one extreme strategy over the suspect records."""
    code = {"nofix": Action.RETAIN, "repairall": Action.REPAIR,
            "deleteall": Action.DELETE, "downweightall": Action.DOWNWEIGHT}[name]
    return np.full(size, int(code))


def admissible_pair(anchors_frame: pd.DataFrame, axis_x: str, axis_y: str) -> bool:
    """Check that the four uniform strategies occupy distinct points on the two axes."""
    points = anchors_frame[[axis_x, axis_y]].to_numpy(dtype=float)
    assert len(points) == len(EXTREMES), f"an anchor frame holds {len(EXTREMES)} rows, got {len(points)}"
    if not np.isfinite(points).all():
        return False
    gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    return bool(gaps[~np.eye(len(points), dtype=bool)].min() > ANCHOR_SEPARATION)


def icl_accuracy(adapter, table: pd.DataFrame, weight: np.ndarray, label: str,
                 features: list[str], test: tuple[pd.DataFrame, np.ndarray]) -> float:
    """Consumer accuracy of one allocation read as an in-context support set."""
    test_X, test_y = test
    kept = np.flatnonzero(weight > 0)
    if kept.size < 5:
        return float("nan")
    support, query = ordinal_encode(table.iloc[kept][features].astype(str), test_X[features].astype(str))
    labels = table[label].astype(str).to_numpy()[kept]
    if np.unique(labels).size < 2:
        return float("nan")
    adapter.fit_icl(support, labels)
    return float((np.asarray(adapter.predict(query)).astype(str) == np.asarray(test_y).astype(str)).mean())


def finetune_accuracy_of(table: pd.DataFrame, weight: np.ndarray, label: str, features: list[str],
                         reference: pd.DataFrame, test: tuple[pd.DataFrame, np.ndarray],
                         cfg: CARVEPrepConfig) -> float:
    """Consumer accuracy of one allocation read as a post-training set."""
    from posttrain.tabpfn_lane.common import finetune_accuracy
    y = table[label].astype(str).to_numpy()
    reference_pair = (reference[features], reference[label].astype(str).to_numpy())
    return finetune_accuracy(table, y, weight, reference_pair, test, cfg)


def main() -> int:
    """Sample the allocation space and record every candidate axis against consumer accuracy."""
    parser = argparse.ArgumentParser(description="F0 quality-state screening.")
    add_common_args(parser, "f0_state_screening_raw.csv")
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--stage", choices=["icl", "finetune"], default="icl")
    parser.add_argument("--stage1_csv", default=None,
                        help="finetune stage: the icl csv to draw the stratified subsample from")
    parser.add_argument("--rho", type=float, default=0.4, help="contamination of the mixture injection")
    parser.set_defaults(rhos=None, error_types=["mixture"], consumers=["train_set"])
    args = parser.parse_args()
    rho = args.rho
    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("dataset", "seed", "stage", "sample", "strategy", "accuracy", "status"))
    for dataset in args.datasets:
        for seed in args.seeds:
            cfg = build_config(args, seed)
            blob = load_blob(dataset, args, seed)
            adapter = make_adapter(cfg)
            split = build_split(blob, seed, args.reference_rows)
            dirty, _truth = inject_training(split, error_spec("mixture", rho), seed,
                                            blob.fds, blob.label_column)
            features, label = blob.feature_columns, blob.label_column
            evidence = collect_evidence(dirty, blob.fds, cfg, np.zeros(dirty.shape))
            unresolved = unresolved_structural(evidence, list(dirty.columns), blob.fds)
            suspects = np.flatnonzero(evidence.suspect.any(axis=1))
            directed = (np.asarray(evidence.tier) >= 2.0).any(axis=1)
            if suspects.size < 10:
                print(f"skip {dataset} seed {seed}: {suspects.size} suspect records", flush=True)
                continue
            dirty_correct = dirty.astype(str).to_numpy() == split.train_df.astype(str).to_numpy()
            reducible = _reducible_loss(dirty, label, features, split.reference_df)
            prior = evidence.record_prior if evidence.record_prior is not None else np.ones(len(dirty))
            test = (split.test_X, split.test_y)
            rng = np.random.default_rng(seed)
            plan = _sample_plan(args, suspects.size, rng)
            for index, (name, actions) in enumerate(plan):
                if sink.has(dataset=dataset, seed=seed, rho=rho, stage=args.stage, sample=index):
                    continue
                started = time.perf_counter()
                row = {"dataset": dataset, "seed": seed, "rho": rho, "stage": args.stage,
                       "sample": index, "strategy": name, "status": "ok", "error": ""}
                try:
                    table, weight = apply_allocation(dirty, actions, suspects, evidence, cfg)
                    row.update(axis_values(table, weight, split.train_df, label, features,
                                           evidence, directed, reducible, prior, dirty_correct))
                    row["n_kept"] = int((weight > 0).sum())
                    if args.stage == "icl":
                        accuracy = icl_accuracy(adapter, table, weight, label, features, test)
                        if not np.isfinite(accuracy):
                            # Use majority-class accuracy for an unscorable in-context allocation.
                            accuracy = _majority_accuracy(table, weight, label, split.test_y)
                            row["status"] = "degenerate"
                        row["accuracy"] = round(accuracy, 4)
                    else:
                        row["accuracy"] = round(finetune_accuracy_of(table, weight, label, features,
                                                                     split.reference_df, test, cfg), 4)
                except Exception as exc:                       # Record the exception and continue with the next sample.
                    sink.write(failed_row(row, exc))
                    continue
                row["wall_seconds"] = round(time.perf_counter() - started, 2)
                sink.write(row)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


def _majority_accuracy(table: pd.DataFrame, weight: np.ndarray, label: str,
                       test_y: np.ndarray) -> float:
    """Score the majority retained label or the test majority for an empty training set."""
    kept = np.asarray(weight, dtype=float) > 0
    truth = np.asarray(test_y).astype(str)
    labels = table[label].astype(str).to_numpy()[kept]
    if labels.size == 0:
        values, counts = np.unique(truth, return_counts=True)
        return float(counts.max() / counts.sum())
    values, counts = np.unique(labels, return_counts=True)
    return float((truth == values[int(np.argmax(counts))]).mean())


def _reducible_loss(dirty: pd.DataFrame, label: str, features: list[str],
                    reference: pd.DataFrame) -> np.ndarray:
    """Per-record reducible loss, the held-out loss minus the loss a model fitted on clean data reaches."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    train_x, reference_x = ordinal_encode(dirty[features].astype(str), reference[features].astype(str))
    y = dirty[label].astype(str).to_numpy()
    reference_y = reference[label].astype(str).to_numpy()
    held = np.zeros(len(y))
    for fit_index, out_index in KFold(5, shuffle=True, random_state=0).split(train_x):
        if np.unique(y[fit_index]).size < 2:
            continue
        model = LogisticRegression(max_iter=300).fit(train_x[fit_index], y[fit_index])
        probability = model.predict_proba(train_x[out_index])
        classes = list(model.classes_)
        for position, record in enumerate(out_index):
            p = probability[position, classes.index(y[record])] if y[record] in classes else 1e-6
            held[record] = -np.log(max(p, 1e-9))
    if np.unique(reference_y).size >= 2:
        clean_model = LogisticRegression(max_iter=300).fit(reference_x, reference_y)
        classes = list(clean_model.classes_)
        probability = clean_model.predict_proba(train_x)
        base = np.array([-np.log(max(probability[i, classes.index(y[i])], 1e-9)) if y[i] in classes else 20.0
                         for i in range(len(y))])
        held = np.maximum(held - base, 0.0)
    return held


def _sample_plan(args: argparse.Namespace, n_suspect: int,
                 rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    """The four extreme strategies followed by Dirichlet-sampled action vectors."""
    plan = [(name, extreme_actions(name, n_suspect)) for name in EXTREMES]
    # Sample action vectors by strata of their in-context accuracy.
    seeds = None
    if args.stage == "finetune" and args.stage1_csv:
        frame = pd.read_csv(args.stage1_csv)
        frame = frame[(frame.status == "ok") & (frame.strategy == "sampled")]
        strata = pd.qcut(frame["accuracy"].rank(method="first"),
                         q=min(args.samples, max(len(frame) // 4, 2)), labels=False, duplicates="drop")
        chosen = frame.assign(_s=strata).groupby("_s", group_keys=False).sample(1, random_state=0)
        seeds = sorted(int(v) for v in chosen["sample"])
        print(f"stage two redraws {len(seeds)} stratified allocations", flush=True)
    total = args.samples if seeds is None else max(seeds) + 1
    keep = set(seeds) if seeds is not None else None
    for index in range(total):
        weights = rng.dirichlet(np.ones(4) * rng.uniform(0.3, 3.0))
        vector = rng.choice(4, size=n_suspect, p=weights)
        if keep is None or (index + len(EXTREMES)) in keep:
            plan.append(("sampled", vector))
    return plan


if __name__ == "__main__":
    raise SystemExit(main())
