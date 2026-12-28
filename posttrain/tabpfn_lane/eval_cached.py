"""Post-train and evaluate cached preparations on the reconstructed split."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from posttrain.tabpfn_lane.driver_io import (RowSink, add_common_args, build_config, failed_row,  # noqa: I001
                                             load_blob)

import numpy as np
import pandas as pd

from posttrain.tabpfn_lane.common import (DegenerateArm, balanced_correctness, build_split, finetune_accuracy,
                                          training_reference)

LABEL, WEIGHT = "__label__", "__sample_weight__"
FIELDS = ("dataset", "seed", "method", "source", "train_seed", "tag", "status", "error",
          "test_acc", "balanced_acc", "macro_f1", "minority_recall", "class_recall", "pred_counts",
          "test_counts", "all_one_class", "all_test_majority", "ref_acc", "best_epoch",
          "n_rows", "n_kept", "n_test", "n_ref_used", "n_ref_stop", "append_reference",
          "train_seconds", "wall_seconds", "split_check", "cell_dir")
KEYS = ("dataset", "seed", "method", "source", "train_seed", "tag")


def read_prepared(folder: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The prepared table of one cached cell as (features and label frame, labels, weights)."""
    path = folder / "train.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    labels = frame.pop(LABEL).to_numpy().astype(str)
    weights = frame.pop(WEIGHT).astype(float).to_numpy()
    frame = frame.replace("", np.nan)
    return frame, labels, weights


def split_check(prepared: pd.DataFrame, clean_train: pd.DataFrame, features: list[str]) -> float | str:
    """Share of feature cells equal to the rebuilt clean training part (1.0 expected for the Clean arm)."""
    if len(prepared) != len(clean_train) or not all(c in prepared.columns for c in features):
        return ""
    a = prepared[features].astype(str).to_numpy()
    b = clean_train[features].astype(str).to_numpy()
    return round(float((a == b).mean()), 6)


def class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Per-class recall, the predicted and true class counts, and the one-class flags."""
    y_true, y_pred = np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str)
    classes, counts = np.unique(y_true, return_counts=True)
    recall = {str(c): round(float((y_pred[y_true == c] == c).mean()), 6) for c in classes}
    minority = str(classes[int(np.argmin(counts))])
    majority = str(classes[int(np.argmax(counts))])
    pred_values, pred_counts = np.unique(y_pred, return_counts=True)
    from sklearn.metrics import f1_score
    return {"class_recall": json.dumps(recall, sort_keys=True),
            "minority_recall": recall[minority],
            "pred_counts": json.dumps({str(v): int(n) for v, n in zip(pred_values, pred_counts)}, sort_keys=True),
            "test_counts": json.dumps({str(v): int(n) for v, n in zip(classes, counts)}, sort_keys=True),
            "all_one_class": int(len(pred_values) == 1),
            "all_test_majority": int(bool(np.all(y_pred == majority))),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def parse_cells(args: argparse.Namespace) -> list[tuple[str, Path]]:
    """(row name, cached cell folder) pairs from ``--cell name=dir`` and ``--cells_root`` with ``--methods``."""
    cells = []
    for item in args.cell or []:
        name, _, folder = item.partition("=")
        cells.append((name, Path(folder)))
    if args.cells_root:
        root = Path(args.cells_root)
        names = args.methods or sorted(p.name for p in root.iterdir() if (p / "train.csv").exists())
        cells.extend((name, root / name) for name in names)
    return cells


def main() -> int:
    """Rebuild the split once per (dataset, seed), then post-train and score every cached cell."""
    parser = argparse.ArgumentParser(description="Final post-training of cached prepared tables.")
    add_common_args(parser, "eval_cached_raw.csv")
    parser.add_argument("--dataset", required=True, help="dataset name as F2 took it, e.g. tep/fault04")
    parser.add_argument("--seed", type=int, required=True, help="data seed the cached cells were prepared under")
    parser.add_argument("--cell", nargs="*", default=None, metavar="NAME=DIR")
    parser.add_argument("--cells_root", default=None, help="folder holding one sub-folder per method")
    parser.add_argument("--methods", nargs="*", default=None, help="sub-folders of --cells_root to score")
    parser.add_argument("--source", default="", help="free label of where the cached tables came from")
    parser.add_argument("--train_seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--tag", default="")
    parser.add_argument("--pred_dir", default=None, help="root of the per-record prediction files")
    parser.add_argument("--append_reference", action="store_true")
    parser.add_argument("--reference_subsample", type=int, default=0)
    args = parser.parse_args()

    cells = parse_cells(args)
    assert cells, "no cached cell given (use --cell or --cells_root)"
    sink = RowSink(args.out, FIELDS, KEYS,
                   report_fields=("dataset", "method", "train_seed", "test_acc", "balanced_acc",
                                  "minority_recall", "all_one_class", "status"))
    cfg = build_config(args, args.seed)
    blob = load_blob(args.dataset, args, args.seed)
    split = build_split(blob, args.seed, args.reference_rows)
    features, label_column = list(blob.feature_columns), blob.label_column
    test = (split.test_X, split.test_y)
    ref_fit = ref_stop = None
    if args.reference_subsample or args.append_reference:
        from posttrain.tabpfn_lane.reference_subsample import subsample_reference, with_reference
        sub = subsample_reference(split.reference_df, label_column, args.reference_subsample, args.seed)
        split = with_reference(split, sub.frame)
        ref_fit, ref_stop = sub.ref_fit, sub.ref_stop
    if args.append_reference:
        frame = ref_stop
    else:
        frame = training_reference(split, cfg)
    reference = (frame[features], frame[label_column].astype(str).to_numpy())

    for name, folder in cells:
        method = f"{name}_plus_ref" if args.append_reference else name
        base = {"dataset": args.dataset, "seed": args.seed, "method": method, "source": args.source,
                "tag": args.tag, "status": "ok", "error": "", "cell_dir": str(folder),
                "append_reference": int(args.append_reference), "n_test": int(len(split.test_y)),
                "n_ref_used": int(len(split.reference_df)),
                "n_ref_stop": int(len(frame)) if args.append_reference else ""}
        pending = [ts for ts in args.train_seeds if not sink.has(**base, train_seed=ts)]
        if not pending:
            continue
        try:
            train_df, y, w = read_prepared(folder)
            check = split_check(train_df, split.train_df, features)
            n_rows = len(train_df)
            if args.append_reference:
                from posttrain.tabpfn_lane.reference_subsample import append_reference
                train_df, y, w = append_reference((train_df, y, w), ref_fit, label_column)
        except Exception as exc:
            for ts in pending:
                sink.write(failed_row({**base, "train_seed": ts}, exc))
            continue
        base.update({"split_check": check, "n_rows": n_rows,
                     "n_kept": int((np.asarray(w) > 0).sum())})
        for ts in pending:
            row = {**base, "train_seed": ts}
            diagnostics: dict = {"_want_predictions": True}
            started = time.perf_counter()
            try:
                row["test_acc"] = round(finetune_accuracy(train_df, y, w, reference, test, cfg,
                                                          diagnostics=diagnostics, train_seed=ts), 4)
                predictions = diagnostics["_predictions"]
                row.update({"balanced_acc": round(diagnostics["balanced_acc"], 4),
                            "ref_acc": round(diagnostics.get("ref_acc", float("nan")), 4),
                            "best_epoch": diagnostics.get("best_epoch", ""),
                            "train_seconds": diagnostics.get("train_seconds", "")})
            except DegenerateArm as exc:
                # Predict the majority retained label, using the test majority if the training set is empty.
                survivors = np.asarray(y).astype(str)[np.asarray(w) > 0]
                truth = np.asarray(split.test_y).astype(str)
                pool = survivors if survivors.size else truth
                values, counts = np.unique(pool, return_counts=True)
                constant = values[int(np.argmax(counts))]
                y_pred = np.full(truth.shape, constant)
                correct = (y_pred == truth).astype(float)
                predictions = {"y_true": truth, "y_pred": y_pred}
                row.update({"test_acc": round(float(correct.mean()), 4),
                            "balanced_acc": round(balanced_correctness(correct, truth), 4),
                            "status": "degenerate", "error": str(exc)})
            except Exception as exc:
                sink.write(failed_row(row, exc))
                continue
            row.update(class_metrics(predictions["y_true"], predictions["y_pred"]))
            row["wall_seconds"] = round(time.perf_counter() - started, 2)
            if args.pred_dir:
                out = Path(args.pred_dir) / args.dataset / f"seed{args.seed}" / method
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / f"pred_ts{ts}.npz",
                                    **{k: np.asarray(v) for k, v in predictions.items()})
            sink.write(row)
    sink.close()
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
