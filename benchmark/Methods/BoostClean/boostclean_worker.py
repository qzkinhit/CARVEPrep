"""Fit BoostClean on the supplied table and export the repaired rows."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Provide the pandas methods used by ActiveDetect.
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

# Keep the dimensions of the mode array for two-index access.
import scipy.stats as _scipy_stats

_orig_mode = _scipy_stats.mode


def _mode_keepdims(a, axis=None, **kw):
    kw.pop("keepdims", None)
    return _orig_mode(a, axis=axis, keepdims=True, **kw)


_scipy_stats.mode = _mode_keepdims

ACTIVEDETECT = Path(__file__).resolve().parent / "activedetect_root"


def main() -> int:
    """Run BoostClean in validation mode and save the repaired table."""
    parser = argparse.ArgumentParser(description="BoostClean worker for the isolated environment.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    sys.path.insert(0, str(ACTIVEDETECT))
    from activedetect.error_detectors.ErrorDetector import ErrorDetector            # noqa: F401
    from activedetect.error_detectors.PuncErrorModule import PuncErrorModule
    from activedetect.error_detectors.QuantitativeErrorModule import QuantitativeErrorModule
    from activedetect.learning.BoostClean import BoostClean
    from activedetect.reporting.CSVLogging import CSVLogging

    work = Path(args.work)
    dirty = pd.read_csv(work / "dirty.csv", dtype=str, keep_default_na=False)

    # Map empty strings and numeric overflow to the missing-value marker.
    def _sanitize(value) -> str:
        s = str(value)
        if s.strip() == "":
            return "empty"
        try:
            f = float(s)
            if not np.isfinite(f) or abs(f) > 1e30:
                return "empty"
        except ValueError:
            pass
        return s

    dirty = dirty.map(_sanitize)

    started = time.perf_counter()
    labels_raw = dirty[args.label].astype(str).tolist()
    feature_columns = [c for c in dirty.columns if c != args.label]
    features = dirty[feature_columns].astype(str).values.tolist()
    # Encode class labels as consecutive integers for scoring.
    from sklearn.preprocessing import LabelEncoder
    encoder = LabelEncoder()
    labels = encoder.fit_transform(labels_raw).tolist()

    from sklearn.ensemble import RandomForestClassifier
    modules = [QuantitativeErrorModule, PuncErrorModule]
    config = [{"thresh": 10.0}, {}]
    logging = CSVLogging(str(work / "boostclean_log.csv"))
    bc = BoostClean(modules=modules, config=config,
                    base_model=RandomForestClassifier(n_estimators=10, random_state=0),
                    features=features, labels=labels, logging=logging,
                    wrong_cells=[])
    ensemble, rep_tuples, _clf = bc.run(j=args.rounds)

    # The output lists surviving labeled training rows followed by the original test rows.
    n = len(dirty)
    train_idx = int(n * 0.8)
    n_test = n - train_idx

    def decode_label(raw):
        try:
            return encoder.classes_[int(float(raw))]
        except (TypeError, ValueError, IndexError):
            return None

    if rep_tuples:
        n_surviving_train = len(rep_tuples) - n_test
        rows = []
        for i, row in enumerate(rep_tuples):
            if i < n_surviving_train and len(row) == len(feature_columns) + 1:
                feats, label = row[:-1], decode_label(row[-1])
                if label is None:
                    label = labels_raw[i]
            else:
                feats = row
                original = train_idx + (i - n_surviving_train)
                label = labels_raw[original] if 0 <= original < n else labels_raw[i]
            rows.append(list(feats) + [label])
        repaired = pd.DataFrame(rows, columns=feature_columns + [args.label])
        repaired = repaired[list(dirty.columns)]
    else:
        repaired = dirty
    repaired.to_csv(work / "repaired.csv", index=False)
    (work / "report.json").write_text(json.dumps({
        "ensemble_size": len(ensemble) if ensemble is not None else 0,
        "n_input_rows": len(dirty), "n_output_rows": len(repaired),
        "seconds": round(time.perf_counter() - started, 2),
        "supervision": "validation-only (no wrong-cell ground truth)"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
