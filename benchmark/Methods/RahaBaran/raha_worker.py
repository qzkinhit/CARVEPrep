"""Detect and correct cells using labels derived from the reference frame."""
from __future__ import annotations

import argparse
import json
import os
import time
from functools import partial
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import multiprocessing as mp

import numpy as np
import pandas as pd

if mp.get_start_method(allow_none=True) != "fork":
    mp.set_start_method("fork", force=True)     # Use fork for Raha worker processes.

# Provide the pandas methods used by Raha.
if not hasattr(pd.DataFrame, "append"):
    def _append(self, other, ignore_index=False, **kw):
        frame = other if isinstance(other, pd.DataFrame) else pd.DataFrame([other])
        return pd.concat([self, frame], ignore_index=ignore_index)
    pd.DataFrame.append = _append
if not hasattr(pd.Series, "append"):
    pd.Series.append = lambda self, other, ignore_index=False, **kw: pd.concat(
        [self, other], ignore_index=ignore_index)
if not hasattr(pd.DataFrame, "iteritems"):
    pd.DataFrame.iteritems = pd.DataFrame.items

MISSING = {"", "nan", "none", "<null>", "na", "n/a", "?", "-"}


def build_frame_labeler(dirty: pd.DataFrame, reference: pd.DataFrame, fds: list):
    """Build a cell labeler from reference statistics and dependency mappings."""
    stats = {}
    for c in dirty.columns:
        if c not in reference.columns:
            continue
        vals = reference[c].astype(str)
        numeric = pd.to_numeric(vals, errors="coerce")
        mode = str(vals.mode().iloc[0]) if len(vals) else ""
        if numeric.notna().mean() > 0.9 and vals.nunique() > 10:
            stats[c] = ("num", float(numeric.min()), float(numeric.max()), mode)
        else:
            stats[c] = ("cat", set(vals.unique()), None, mode)
    fd_maps = {}
    for a, b in fds:
        if a in reference.columns and b in reference.columns and a in dirty.columns:
            grp = reference.groupby(reference[a].astype(str))[b].agg(
                lambda s: str(s.astype(str).mode().iloc[0]))
            fd_maps[(a, b)] = grp.to_dict()

    def labeler(self, d):
        i = d.sampled_tuple
        d.labeled_tuples[i] = 1
        for j, c in enumerate(dirty.columns):
            value = d.dataframe.iloc[i, j]
            s = str(value)
            err, correction = 0, value
            st = stats.get(c)
            if st is not None:
                if s.strip().lower() in MISSING:
                    err, correction = 1, st[3]
                elif st[0] == "cat" and s not in st[1]:
                    err, correction = 1, st[3]
                elif st[0] == "num":
                    fv = pd.to_numeric(pd.Series([s]), errors="coerce").iloc[0]
                    if not np.isfinite(fv) or fv < st[1] or fv > st[2]:
                        err, correction = 1, st[3]
                for (a, b), mapping in fd_maps.items():
                    if b == c:
                        a_value = str(d.dataframe.iloc[i][a])
                        if a_value in mapping and mapping[a_value] != s:
                            err, correction = 1, mapping[a_value]
            d.labeled_cells[(i, j)] = [err, correction]

    return labeler


def main() -> int:
    """Write Raha detections and Baran corrections to the working directory."""
    parser = argparse.ArgumentParser(description="Raha+Baran worker for the isolated environment.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--budget", type=int, default=20)
    args = parser.parse_args()

    import raha

    workers = int(os.environ["RAHA_WORKERS"]) if "RAHA_WORKERS" in os.environ else None
    if workers is not None:
        mp.Pool = partial(mp.Pool, processes=workers)

    work = Path(args.work)
    dirty = pd.read_csv(work / "dirty.csv", dtype=str, keep_default_na=False)
    reference = pd.read_csv(work / "reference.csv", dtype=str, keep_default_na=False)
    fds = json.loads((work / "fds.json").read_text()) if (work / "fds.json").exists() else []
    fds = [tuple(pair) for pair in fds]
    labeler = build_frame_labeler(dirty, reference, fds)

    # Use the reference-frame labeler for detection and correction.
    raha.Detection.label_with_ground_truth = labeler
    raha.Correction.label_with_ground_truth = labeler
    # Use the dataset name in dBoost filenames and output directories.
    specification = {"name": quote(args.name, safe=""), "path": str(work / "dirty.csv"),
                     "clean_path": str(work / "reference.csv")}

    started = time.perf_counter()
    detector = raha.Detection()
    detector.LABELING_BUDGET = args.budget
    detector.VERBOSE = False
    detector.SAVE_RESULTS = False
    detected_cells = detector.run(specification)
    detect_seconds = time.perf_counter() - started

    detected = np.zeros(dirty.shape, dtype=bool)
    for row, column in detected_cells:
        if 0 <= row < detected.shape[0] and 0 <= column < detected.shape[1]:
            detected[row, column] = True

    started = time.perf_counter()
    dataset = raha.dataset.Dataset(specification)
    dataset.detected_cells = dict(detected_cells)
    corrector = raha.Correction()
    if workers is not None:
        corrector.NUM_WORKERS = workers
    corrector.LABELING_BUDGET = args.budget
    corrector.VERBOSE = False
    corrector.SAVE_RESULTS = False
    corrections = corrector.run(dataset)
    correct_seconds = time.perf_counter() - started

    values = dirty.to_numpy(dtype=object)
    for (row, column), value in corrections.items():
        if 0 <= row < values.shape[0] and 0 <= column < values.shape[1]:
            values[row, column] = value
    pd.DataFrame(values, columns=dirty.columns).to_csv(work / "repaired.csv", index=False)
    np.save(work / "detected.npy", detected)
    (work / "report.json").write_text(json.dumps({
        "dataset": args.name,
        "workers": workers,
        "n_detected_cells": int(detected.sum()), "n_corrections": int(len(corrections)),
        "labeling_budget": args.budget, "detect_seconds": round(detect_seconds, 2),
        "correct_seconds": round(correct_seconds, 2), "raha_version": getattr(raha, "__version__", "unknown"),
        "supervision": "reference-frame labeler (no ground truth)"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
