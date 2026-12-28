"""Count record actions in the preparations selected by CARVEPrep."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from carveprep.config import CARVEPrepConfig  # noqa: E402
from carveprep.core.allocation.record_allocator import allocate_records, budget_mask  # noqa: E402

RETAIN, DOWN, REPAIR, DELETE = 0, 1, 2, 3
NAMES = {0: "K", 1: "W", 2: "R", 3: "D"}
VCOLS = ["v_retain", "v_downweight", "v_repair", "v_delete"]


def value_rule(rec: pd.DataFrame, f: float):
    """The value branch of allocate_records for the full menu, from the stored per-record columns."""
    score = rec.record_score.to_numpy(float)
    contradicted = rec.label_contradicted.astype(bool).to_numpy()
    act = budget_mask(score, f) & ((rec.n_suspect.to_numpy() > 0) | contradicted)
    values = rec[VCOLS].to_numpy(float)
    best = values.argmax(axis=1)
    chosen = np.where(act & (values.max(axis=1) > 0.0), best, RETAIN)
    chosen = np.where((chosen == REPAIR) & (rec.n_gated.to_numpy() == 0), DOWN, chosen)
    chosen = np.where(act & contradicted, DELETE, chosen)
    return chosen.astype(int), act, contradicted


def real_allocator(rec: pd.DataFrame, f: float, menu: str) -> np.ndarray:
    """Recover action counts by applying the allocator to the stored record features."""
    n = len(rec)
    suspect = rec.n_suspect.to_numpy()[:, None] > 0
    gated = rec.n_gated.to_numpy()[:, None] > 0
    ev = SimpleNamespace(tier=np.zeros((n, 1)), gate_passed=gated, suspect=suspect,
                         structural_evidence=np.zeros((n, 1)), error_type=np.full((n, 1), -1),
                         label_contradicted=rec.label_contradicted.astype(bool).to_numpy(),
                         feedback_flag=None, candidate=np.full((n, 1), "x", dtype=object))
    out = allocate_records(pd.DataFrame({"c": ["y"] * n}), ev, rec.record_score.to_numpy(float), f,
                           CARVEPrepConfig(action_menu=menu), [], rec[VCOLS].to_numpy(float))
    return np.asarray(out.action, dtype=int)


def counts(a: np.ndarray) -> dict:
    return {NAMES[k]: int((a == k).sum()) for k in NAMES}


def table_and_seed(path: str) -> tuple[str, int]:
    """Extract the dataset and data seed from a run directory."""
    parts = os.path.normpath(path).split(os.sep)
    return parts[-4], int(parts[-2][len("seed"):])


def analyse(name: str, path: str) -> dict:
    table, seed = table_and_seed(path)
    info = json.load(open(os.path.join(path, "info.json")))
    rec = pd.read_csv(os.path.join(path, "records.csv"), float_precision="round_trip")
    train = pd.read_csv(os.path.join(path, "train.csv"), usecols=["__sample_weight__"], float_precision="round_trip")
    chosen = info["chosen_policy"]
    delivered = rec.action.to_numpy(int)
    contradicted = rec.label_contradicted.astype(bool).to_numpy()
    d = counts(delivered)
    row = dict(src=name, table=table, seed=seed, policy=chosen, is_cp=chosen.startswith("carveprep@"), n=len(rec),
               R=d["R"], D=d["D"], W=d["W"], K=d["K"],
               D_label=int(((delivered == DELETE) & contradicted).sum()),
               D_nolabel=int(((delivered == DELETE) & ~contradicted).sum()),
               n_contradicted=int(contradicted.sum()),
               train_rows_ok=len(train) == len(rec),
               train_w_ok=bool(np.allclose(train["__sample_weight__"], rec.sample_weight)),
               menu=info.get("config", {}).get("action_menu", "full"),
               chk_v_retain_zero=bool((rec.v_retain == 0).all()))
    if not row["is_cp"]:
        return row
    f = float(chosen.split("@")[1])
    vr, act, _ = value_rule(rec, f)
    real = real_allocator(rec, f, row["menu"])
    assert (vr == real).all(), f"{name} {table} {seed}: the numpy expression differs from allocate_records"
    v = counts(vr)
    non_retain_in_act = bool((delivered[~act] == RETAIN).all())
    label_all_deleted = bool((delivered[act & contradicted] == DELETE).all())
    repair_has_gate = bool((rec.n_gated.to_numpy()[delivered == REPAIR] > 0).all())
    matrix = {}
    for a in NAMES:
        for b in NAMES:
            if a != b:
                c = int(((delivered == a) & (vr == b)).sum())
                if c:
                    matrix[f"{NAMES[a]}>{NAMES[b]}"] = c
    w_v = np.ones(len(rec))
    w_v[vr == DOWN] = np.clip(1.0 - 0.75 * rec.record_score.to_numpy()[vr == DOWN], 0.25, 1.0)
    w_v[vr == DELETE] = 0.0
    row.update(f=f, k=int(math.ceil(f * len(rec))), n_act=int(act.sum()), n_label_in_act=int((act & contradicted).sum()),
               n_diff=int((delivered != vr).sum()),
               diff_share_of_act=round(float((delivered != vr).sum()) / max(int(act.sum()), 1), 4),
               Rv=v["R"], Dv=v["D"], Wv=v["W"], Kv=v["K"],
               Dv_label=int(((vr == DELETE) & contradicted).sum()),
               Dv_regressor=int(((vr == DELETE) & ~contradicted).sum()),
               Wv_fallback=int(((rec[VCOLS].to_numpy().argmax(axis=1) == REPAIR) & act & ~contradicted
                                & (rec.n_gated.to_numpy() == 0) & (rec[VCOLS].to_numpy().max(axis=1) > 0)).sum()),
               cells_written_delivered=int(rec.n_gated.to_numpy()[delivered == REPAIR].sum()),
               cells_written_value=int(rec.n_gated.to_numpy()[vr == REPAIR].sum()),
               weight_sum_delivered=round(float(rec.sample_weight.sum()), 2), weight_sum_value=round(float(w_v.sum()), 2),
               transitions=";".join(f"{k}:{c}" for k, c in sorted(matrix.items())),
               chk_outside_act_retained=non_retain_in_act, chk_label_deleted=label_all_deleted,
               chk_repair_gated=repair_has_gate)
    return row


def summary(frame: pd.DataFrame) -> str:
    lines = ["| group | cells | delete only | delete and repair | repair only | other actions | unchanged |",
             "|---|---|---|---|---|---|---|"]
    out = []
    for src, g in frame.groupby("src", sort=False):
        dele, rep, down = g.D > 0, g.R > 0, g.W > 0
        lines.append(f"| {src} | {len(g)} | {int((dele & ~rep & ~down).sum())} | {int((dele & rep).sum())} | "
                     f"{int((rep & ~dele).sum())} | {int((down & ~dele & ~rep).sum())} | {int((~dele & ~rep & ~down).sum())} |")
        cp = g[g.is_cp]
        out.append(f"| {src} | {len(g)} | {len(cp)} | {int(cp.n_diff.sum()) if len(cp) else 0} | {int(cp.D.sum())} | "
                   f"{int(cp.D_label.sum())} | {int(cp.D_nolabel.sum())} | {int(cp.R.sum())} | {int(cp.W.sum())} | "
                   f"{int((cp.n_label_in_act == cp.n_act).sum()) if len(cp) else 0} | "
                   f"{int(cp.Dv_regressor.sum()) if len(cp) else 0} |")
    head = ["", "| group | cells | carveprep@f cells | records that differ from the rule | deletions | with a rejected label "
            "| without | repairs | downweights | cells whose budget holds only rejected labels | deletions from the regressors |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(lines + head + out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", nargs="+", required=True, help="NAME=GLOB of CARVEPrep cell folders")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()
    rows = []
    for item in args.cells:
        name, _, pattern = item.partition("=")
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise SystemExit(f"{name}: no cell folder matches {pattern}")
        rows += [analyse(name, p) for p in paths]
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_csv, index=False)
    chk = [c for c in frame.columns if c.startswith("chk_") or c in ("train_rows_ok", "train_w_ok")]
    print(summary(frame))
    print("\nchecks all true:", {c: bool(frame[c].dropna().astype(bool).all()) for c in chk})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
