"""Compare detection recall on injected functional dependency violations."""
from __future__ import annotations

import argparse
import time

import numpy as np

from carveprep.config import PriorBackend
from carveprep.core.evidence import collect_evidence
from carveprep.core.signals.conditional_entropy import conditional_entropy
from carveprep.core.signals.prior_score import prior_score, record_prior
from carveprep.detectors.error_injector import inject
from posttrain.tabpfn_lane.common import build_split
from posttrain.tabpfn_lane.driver_io import (RowSink, add_common_args, build_config, failed_row,
                                             load_blob)

ARMS = ("label_loss", "cell_leave_in", "cell_crossfit", "structural")
LOO_ARM = "cell_leave_one_out"
CROSSFIT_FOLDS = 5
FIELDS = ("dataset", "fd", "lhs", "rhs", "seed", "arm", "rho", "recall_at_budget", "cond_entropy_nats",
          "median_group_size", "n_rows", "n_viol", "wall_seconds", "status", "error")
KEYS = ("dataset", "fd", "seed", "arm", "rho")


def score_order(score: np.ndarray) -> np.ndarray:
    """Rank scores in descending order using a bitonic sorting network with strict comparisons."""
    count = len(score)
    width = 1 << (count - 1).bit_length()
    values = np.pad(np.asarray(score, dtype=float), (0, width - count), constant_values=-np.inf)
    positions = np.arange(width)
    order = positions.copy()
    block = 2
    while block <= width:
        stride = block // 2
        while stride:
            partner = positions ^ (block - 1 if stride == block // 2 else stride)
            left = positions[positions < partner]
            right = partner[left]
            swap = values[order[left]] < values[order[right]]
            order[left[swap]], order[right[swap]] = order[right[swap]], order[left[swap]]
            stride //= 2
        block *= 2
    return order[:count]


def recall_at_budget(score: np.ndarray, truth: np.ndarray, budget: int) -> float:
    """Fraction of injected violations that fall inside the top ``budget`` records of a score."""
    assert budget > 0 and truth.sum() > 0, "recall at budget needs a positive budget and a violation"
    flagged = np.zeros(truth.shape, dtype=bool)
    flagged[score_order(score)[:budget]] = True
    return float((flagged & truth).sum() / truth.sum())


def arm_score(arm: str, dirty, blob, fd: tuple[str, str], cfg) -> np.ndarray:
    """The per-record score of one arm on the contaminated table, higher meaning more suspect."""
    column = list(dirty.columns).index(fd[1])
    if arm == "label_loss":
        return record_prior(dirty[blob.feature_columns], dirty[blob.label_column].astype(str).to_numpy(),
                            cfg.prior_backend, cfg.prior_k_folds, cfg.seed, cfg.device, None)
    if arm == "structural":
        prior = np.zeros(dirty.shape, dtype=float)
        return collect_evidence(dirty, [fd], cfg, prior).structural_evidence[:, column]
    folds = {"cell_leave_in": 1, "cell_crossfit": CROSSFIT_FOLDS, LOO_ARM: len(dirty)}[arm]
    return prior_score(dirty, cfg.prior_backend, folds, len(dirty), cfg.seed, cfg.device, None,
                       columns=[column])[:, column]


def main() -> int:
    """Sweep the F3 grid over every functional dependency of every dataset."""
    parser = argparse.ArgumentParser(description="F3 dependency detection recall over four scoring arms.")
    add_common_args(parser, "f3_blindness_watershed_raw.csv")
    parser.add_argument("--arms", nargs="*", default=list(ARMS))
    parser.add_argument("--loo", action="store_true",
                        help="add the leave-one-out arm; it refits once per record per column, keep max_rows small")
    parser.set_defaults(datasets=["hospitals", "flights", "tax", "adult"], seeds=[0, 1, 2],
                        max_rows=600, reference_rows=200, rhos=[0.10],
                        error_types=["fd_violation"], consumers=["train_set"])
    args = parser.parse_args()
    arms = list(args.arms) + ([LOO_ARM] if args.loo else [])

    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("dataset", "fd", "seed", "arm", "recall_at_budget",
                                  "cond_entropy_nats", "median_group_size", "wall_seconds", "status"))
    for dataset in args.datasets:
        for seed in args.seeds:
            cfg = build_config(args, seed, prior_backend=PriorBackend.LIGHTGBM)
            blob = load_blob(dataset, args, seed)
            split = build_split(blob, seed, args.reference_rows)
            entropy = conditional_entropy(split.train_df, blob.fds)
            for fd in blob.fds:
                for rho in args.rhos:
                    dirty, mask = inject(split.train_df, "fd_violation", rho, seed, fd=fd)
                    truth = mask[fd[1]].to_numpy().astype(bool)
                    base = {"dataset": dataset, "fd": f"{fd[0]}->{fd[1]}", "lhs": fd[0], "rhs": fd[1],
                            "seed": seed, "rho": rho, "n_rows": len(dirty), "n_viol": int(truth.sum()),
                            "cond_entropy_nats": round(float(entropy[fd]), 6),
                            "median_group_size": float(split.train_df.groupby(fd[0]).size().median()),
                            "status": "ok", "error": ""}
                    for arm in arms:
                        if sink.has(**base, arm=arm):
                            continue
                        row = {**base, "arm": arm}
                        if base["n_viol"] == 0:
                            sink.write({**row, "status": "skipped",
                                        "error": f"no violation injected into {fd[0]}->{fd[1]} at rho={rho}"})
                            continue
                        started = time.perf_counter()
                        try:
                            score = arm_score(arm, dirty, blob, fd, cfg)
                            row["recall_at_budget"] = round(recall_at_budget(score, truth, base["n_viol"]), 4)
                        except Exception as exc:
                            sink.write(failed_row(row, exc))
                            continue
                        row["wall_seconds"] = round(time.perf_counter() - started, 2)
                        sink.write(row)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
