"""Measure the change in probe loss after injecting errors into instruction records."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def paired_stats(after: np.ndarray, before: np.ndarray, seed: int = 0, n_boot: int = 2000) -> dict:
    """Mean, standard error, bootstrap interval and positive share of after minus before."""
    diff = np.asarray(after, float) - np.asarray(before, float)
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(n_boot)])
    return {"mean_diff": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(diff.size)),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "share_up": float((diff > 0).mean()), "share_down": float((diff < 0).mean()),
            "n": int(diff.size), "before_mean": float(np.mean(before)), "after_mean": float(np.mean(after))}


def changed_rows(before, after) -> dict[int, tuple[str, str, str]]:
    """Records whose text an injection changed, as repair-style rewrites of the probe's pool."""
    cols = ["instruction", "input", "response"]
    b = before[cols].astype(str).to_numpy()
    a = after[cols].astype(str).to_numpy()
    rows = np.flatnonzero((a != b).any(axis=1))
    return {int(r): (str(a[r, 0]), str(a[r, 1]), str(a[r, 2])) for r in rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rho", type=float, default=0.4)
    parser.add_argument("--rate", type=float, default=0.35)
    parser.add_argument("--scorer", choices=["icl", "lora"], default="icl")
    parser.add_argument("--score_records", type=int, default=128)
    parser.add_argument("--demos", type=int, default=3)
    parser.add_argument("--demo_tokens", type=int, default=256)
    parser.add_argument("--icl_batch", type=int, default=4)
    parser.add_argument("--lora_steps", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--skip_check1", action="store_true")
    parser.add_argument("--skip_check2", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from sklearn.model_selection import train_test_split

    from carveprep.core.adoption.text_probe import ResponseLossCache
    from carveprep.core.allocation.text_action_value import make_probe, repaired_records, scoring_candidates
    from carveprep.core.evidence.text_channels import collect_text_evidence
    from carveprep.detectors.text_injector import TEXT_ERROR_FAMILIES, inject_text_mixture, text_error_spec
    from carveprep.models.qwen_text import QwenTextAdapter
    from posttrain.llm_lane.common import inject_training, text_config
    from posttrain.llm_lane.text_data import build_text_split, load_pool

    started = time.perf_counter()
    options = {"scorer": args.scorer, "demos": args.demos, "demo_tokens": args.demo_tokens,
               "icl_batch": args.icl_batch, "lora_steps": args.lora_steps, "batch_size": args.batch_size}
    adapter = QwenTextAdapter(args.model, device=args.device, seed=args.seed)
    pool = load_pool("alpaca", 5000, seed=0)
    split = build_text_split(pool, args.seed, 3500, 200, 500)
    seed = args.seed
    pool_idx, score_idx = train_test_split(np.arange(len(split.train_df)), test_size=0.3, random_state=seed)
    pick = np.sort(np.random.default_rng(seed).choice(len(score_idx), size=args.score_records, replace=False))
    out = {"args": vars(args), "check1": {}, "check2": {}}

    # Hold demonstration positions fixed across the clean and corrupted pools.
    clean_pool = split.train_df.iloc[pool_idx].reset_index(drop=True)
    scoring = split.train_df.iloc[score_idx].reset_index(drop=True).iloc[pick].reset_index(drop=True)
    probe = None if args.skip_check1 else make_probe(args.scorer, adapter, clean_pool, scoring, seed, options)
    before = None if probe is None else probe.base_losses
    specs = {f"mixture@{args.rho}": text_error_spec(args.rho), f"mixture@{args.rate}": text_error_spec(args.rate)}
    specs.update({f"{family}@{args.rho}": {family: args.rho} for family in TEXT_ERROR_FAMILIES})
    for name, spec in ({} if args.skip_check1 else specs).items():
        injected, masks = inject_text_mixture(clean_pool, spec, seed)
        rewritten = changed_rows(clean_pool, injected)
        after = probe.record_losses(np.ones(len(clean_pool)), rewritten)
        out["check1"][name] = {**paired_stats(after, before, seed), "n_pool_records_changed": len(rewritten)}
        print(f"check1 {name}: {out['check1'][name]}", flush=True)

    # Measure the effect of perturbations within the contaminated pool.
    if not args.skip_check2:
        cfg = text_config(seed, args.device, 0.3)
        dirty, _ = inject_training(split.train_df, args.rho, seed)
        cache = ResponseLossCache(adapter, args.batch_size)
        reference_nll = adapter.nll(split.reference_df, args.batch_size)
        work_pool = dirty.iloc[pool_idx].reset_index(drop=True)
        # Draw scoring records from the held-out portion of the table.
        working_evidence = collect_text_evidence(dirty, cfg, cache.losses(dirty), reference_nll)
        allowed = set(scoring_candidates(score_idx, working_evidence, "clean_evidence").tolist())
        pick2 = np.sort(np.random.default_rng(seed + 1).choice(len(score_idx),
                                                             size=min(2 * args.score_records, len(score_idx)),
                                                             replace=False))
        clean_mask = np.array([int(p) in allowed for p in pick2])
        work_scoring = dirty.iloc[score_idx].reset_index(drop=True).iloc[pick2].reset_index(drop=True)
        out["check2"]["scoring"] = {"n_scoring": int(len(pick2)), "n_without_evidence": int(clean_mask.sum()),
                                    "n_allowed_in_held_aside": int(len(allowed)), "n_held_aside": int(len(score_idx))}
        injected, _ = inject_text_mixture(work_pool, text_error_spec(args.rate), seed)
        evidence = collect_text_evidence(injected, cfg, cache.losses(injected), reference_nll)
        suspect = np.asarray(evidence.suspect, bool).any(axis=1)
        eligible = np.flatnonzero(suspect)
        clean_side = np.flatnonzero(~suspect)
        rng = np.random.default_rng(seed + 7)
        third = rng.choice(eligible, size=eligible.size // 3, replace=False)
        probe2 = make_probe(args.scorer, adapter, injected, work_scoring, seed, options)
        base2 = probe2.base_losses
        repairs = repaired_records(injected, evidence)
        treatments = {}
        w = np.ones(len(injected)); w[third] = 0.0; treatments["delete_suspect_third"] = (w, None)
        if clean_side.size >= third.size:
            other = rng.choice(clean_side, size=third.size, replace=False)
            w = np.ones(len(injected)); w[other] = 0.0; treatments["delete_random_nonsuspect"] = (w, None)
        w = np.ones(len(injected)); w[third] = cfg.min_weight; treatments["downweight_suspect_third"] = (w, None)
        fix = {int(i): repairs[int(i)] for i in third if int(i) in repairs}
        if fix:
            treatments["repair_suspect_third"] = (np.ones(len(injected)), fix)
        out["check2"]["pool"] = {"n_pool": int(len(injected)), "n_eligible": int(eligible.size),
                                 "n_treated": int(third.size), "n_repairable_in_third": int(len(fix)),
                                 "n_repairable": int(len(repairs))}
        for name, (weight, rewritten) in treatments.items():
            after = probe2.record_losses(weight, rewritten)
            out["check2"][name] = paired_stats(after, base2, seed)
            out["check2"][name + "|no_evidence_scoring"] = paired_stats(after[clean_mask], base2[clean_mask], seed)
            out["check2"][name + "|evidence_scoring"] = paired_stats(after[~clean_mask], base2[~clean_mask], seed)
            for key in (name, name + "|no_evidence_scoring", name + "|evidence_scoring"):
                print(f"check2 {key}: {out['check2'][key]}", flush=True)
        out["check2"]["probe_records_scored"] = int(probe2.n_scored)
        out["check2"]["probe_seconds"] = round(probe2.seconds, 2)
    if probe is not None:
        out["probe_records_scored_check1"] = int(probe.n_scored)
        out["probe_seconds_check1"] = round(probe.seconds, 2)
    out["wall_seconds"] = round(time.perf_counter() - started, 2)
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
    print(f"wrote {args.out} wall={out['wall_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
