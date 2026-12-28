"""Evaluate stored preparations with downstream models across model seeds."""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIELDS = ["dataset", "rho", "seed", "method", "consumer", "model_seed", "test_acc", "balanced_acc",
          "macro_f1", "n_rows_table", "n_kept", "n_support", "n_downweighted", "n_test", "n_ref",
          "n_classes_train", "fit_seconds", "status", "error", "source", "align_ok"]
KEY = ("dataset", "rho", "seed", "method", "consumer", "model_seed")
ALL_CONSUMERS = ("tabpfn_icl", "tabicl", "xgboost", "lightgbm", "catboost", "mlp", "logreg", "tabpfn_icl_e8")
ICL_CONSUMERS = ("tabpfn_icl", "tabpfn_icl_e8", "tabicl")


def set_threads(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(n)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def discover(roots: list[str], datasets: set | None, methods: set | None) -> dict:
    """Index prepared tables by dataset, error rate, seed and method and reject duplicate keys."""
    found: dict = {}
    for root in roots:
        for path in sorted(Path(root).rglob("train.csv")):
            method_dir = path.parent
            seed_dir, rho_dir, ds_dir = method_dir.parent, method_dir.parent.parent, method_dir.parent.parent.parent
            if not (seed_dir.name.startswith("seed") and rho_dir.name.startswith("rho")):
                continue
            key = (ds_dir.name, rho_dir.name[3:], int(seed_dir.name[4:]), method_dir.name)
            if datasets and key[0] not in datasets:
                continue
            if methods and key[3] not in methods:
                continue
            if key in found and found[key] != path:
                raise SystemExit(f"duplicate prepared table for {key}: {found[key]} and {path}")
            found[key] = path
    return found


_SPLITS: dict = {}


def get_split(dataset: str, seed: int, max_rows: int, reference_rows: int, data_root: str | None):
    """Reconstruct the tabular experiment split for a dataset and data seed."""
    key = (dataset, seed, max_rows, reference_rows)
    if key not in _SPLITS:
        from tools.dataset_io import load_dataset
        from posttrain.tabpfn_lane.common import build_split
        blob = load_dataset(dataset, max_rows=max_rows, seed=seed, data_root=data_root)
        _SPLITS[key] = (blob, build_split(blob, seed, reference_rows))
    return _SPLITS[key]


def read_prepared(path: Path, split, label_column: str):
    """Read the stored values, labels and weights and check their alignment with the split."""
    import pandas as pd
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    y = raw["__label__"].astype(str).to_numpy()
    w = pd.to_numeric(raw["__sample_weight__"]).to_numpy(dtype=float)
    frame = raw.drop(columns=["__label__", "__sample_weight__"])
    aligned = len(frame) == len(split.train_df) and list(frame.columns) == list(split.train_df.columns)
    if aligned:
        clean_nan = split.train_df.isna().to_numpy()
        values = frame.to_numpy(dtype=object)
        restore = (values == "") & clean_nan
        values[restore] = "nan"
        frame = pd.DataFrame(values, columns=frame.columns)
    return frame, y, w, aligned


def verify_clean_alignment(path: Path, split) -> bool:
    """Check that the stored clean table matches the reconstructed training records."""
    frame, _, _, aligned = read_prepared(path, split, None)
    if not aligned:
        return False
    return bool((frame.astype(str).to_numpy() == split.train_df.astype(str).to_numpy()).all())


def _icl_support(frame, y, w, test_X):
    """Build and encode the weighted support set and query features."""
    import numpy as np
    import pandas as pd
    from carveprep.inference.support_replay import expand_support, support_replay_plan
    from carveprep.utils.encoding import ordinal_encode
    features = list(test_X.columns)
    keep = np.flatnonzero(np.asarray(w, dtype=float) > 0)
    support_enc, test_enc = ordinal_encode(frame.iloc[keep][features].astype(str), test_X.astype(str))
    counts = support_replay_plan(np.asarray(w, dtype=float)[keep])
    support_X, support_y = expand_support(pd.DataFrame(support_enc, columns=features),
                                          np.asarray(y).astype(str)[keep], counts)
    return support_X, np.asarray(support_y).astype(str), test_enc, keep


def _train_frames(frame, y, w, reference, test):
    """Encode the retained training records, reference frame and test features."""
    import numpy as np
    from carveprep.utils.encoding import ordinal_encode
    reference_X, reference_y = reference
    test_X, test_y = test
    features = list(test_X.columns)
    train_enc, ref_enc, test_enc = ordinal_encode(frame[features].astype(str),
                                                  reference_X[features].astype(str), test_X.astype(str))
    keep = np.flatnonzero(np.asarray(w, dtype=float) > 0)
    return train_enc[keep], np.asarray(y).astype(str)[keep], np.asarray(w, dtype=float)[keep], ref_enc, \
        np.asarray(reference_y).astype(str), test_enc


def fit_predict(consumer: str, seed: int, threads: int, frame, y, w, split, label_column):
    """Returns (y_pred strings, proba matrix, proba label strings, n_support)."""
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(threads)
    features = list(split.test_X.columns)
    reference = (split.reference_df[features], split.reference_df[label_column].astype(str).to_numpy())
    test = (split.test_X, split.test_y)
    if consumer in ICL_CONSUMERS:
        sX, sy, tX, keep = _icl_support(frame, y, w, split.test_X)
        if len(sX) < 2 or len(np.unique(sy)) < 2:
            raise DegenerateTable(f"{len(sX)} support records, {len(np.unique(sy))} classes", sy)
        if consumer.startswith("tabpfn"):
            from tabpfn import TabPFNClassifier
            from carveprep.training.finetune_data import class_codes, shared_feature_matrices
            import carveprep.models.tabpfn_compat  # noqa: F401
            support, query = shared_feature_matrices(sX, pd.DataFrame(tX, columns=features))
            (codes,), classes = class_codes(sy)
            model = TabPFNClassifier(device="cpu", n_estimators=1 if consumer == "tabpfn_icl" else 8,
                                     ignore_pretraining_limits=True, random_state=seed)
            model.fit(support, codes)
            proba = model.predict_proba(query)
            labels = np.asarray(classes).astype(str)[np.asarray(model.classes_).astype(int)]
        else:
            from tabicl import TabICLClassifier
            model = TabICLClassifier(device="cpu", random_state=seed)
            # Convert infinite values to NaN for TabICL imputation.
            model.fit(_finite(sX.to_numpy(dtype=float)), sy)
            proba = model.predict_proba(_finite(np.asarray(tX, dtype=float)))
            labels = np.asarray(model.classes_).astype(str)
        return labels[np.argmax(proba, axis=1)], proba, labels, len(sX)

    Xtr, ytr, wtr, Xref, yref, Xte = _train_frames(frame, y, w, reference, test)
    classes = np.unique(ytr)
    if len(Xtr) < 2 or len(classes) < 2:
        raise DegenerateTable(f"{len(Xtr)} kept records, {len(classes)} classes", ytr)
    Xtr, Xref, Xte = _finite(Xtr), _finite(Xref), _finite(Xte)
    if consumer in ("logreg", "mlp"):
        Xtr, Xref, Xte = _dense_inputs(Xtr, Xref, Xte)
    if consumer == "xgboost":
        # Clip numeric features to the float32 range for XGBoost.
        big = float(np.finfo(np.float32).max) / 2
        Xtr, Xte = np.clip(Xtr, -big, big), np.clip(Xte, -big, big)
    code = {c: i for i, c in enumerate(classes)}
    ytr_c = np.array([code[c] for c in ytr])
    if consumer == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(random_state=seed, n_jobs=threads, verbosity=0)
        model.fit(Xtr, ytr_c, sample_weight=wtr)
        proba = model.predict_proba(Xte)
    elif consumer == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(random_state=seed, n_jobs=threads, verbose=-1)
        model.fit(Xtr, ytr_c, sample_weight=wtr)
        proba = model.predict_proba(Xte)
    elif consumer == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(random_seed=seed, thread_count=threads, verbose=False,
                                   allow_writing_files=False)
        model.fit(Xtr, ytr_c, sample_weight=wtr)
        proba = model.predict_proba(Xte)
    elif consumer == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(Xtr)
        model = LogisticRegression(max_iter=5000, random_state=seed)
        model.fit(scaler.transform(Xtr), ytr_c, sample_weight=wtr)
        proba = model.predict_proba(scaler.transform(Xte))
    elif consumer == "mlp":
        proba = _mlp(Xtr, ytr_c, wtr, Xref, np.array([code.get(c, -1) for c in yref]), Xte, len(classes), seed)
    else:
        raise ValueError(consumer)
    proba = np.asarray(proba, dtype=float)
    assert proba.shape[1] == len(classes), (proba.shape, len(classes))
    return classes[np.argmax(proba, axis=1)], proba, classes.astype(str), len(Xtr)


def _finite(X):
    """Replace infinite values with NaN."""
    import numpy as np
    X = np.array(X, dtype=float, copy=True)
    X[~np.isfinite(X)] = np.nan
    return X


def _dense_inputs(Xtr, *others):
    """Impute missing values and clip each column using the training median and percentile bounds."""
    import numpy as np
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fill = lambda X: np.where(np.isnan(X), med[None, :], X)
    Xtr = fill(Xtr)
    lo, hi = np.percentile(Xtr, 0.5, axis=0), np.percentile(Xtr, 99.5, axis=0)
    return [np.clip(X, lo, hi) for X in (Xtr, *[fill(o) for o in others])]


def _mlp(Xtr, ytr, wtr, Xref, yref, Xte, n_classes, seed, max_epochs=300, patience=20):
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scaler = StandardScaler().fit(Xtr)
    to_t = lambda a: torch.tensor(np.nan_to_num(scaler.transform(a)), dtype=torch.float32)
    xt, xr, xe = to_t(Xtr), to_t(Xref), to_t(Xte)
    yt, wt = torch.tensor(ytr, dtype=torch.long), torch.tensor(wtr, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, n_classes))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best, best_state, wait = -1.0, None, 0
    for _epoch in range(max_epochs):
        net.train()
        order = rng.permutation(len(xt))
        for start in range(0, len(order), 128):
            idx = torch.tensor(order[start:start + 128])
            loss = torch.nn.functional.cross_entropy(net(xt[idx]), yt[idx], reduction="none")
            loss = (loss * wt[idx]).sum() / wt[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = float((net(xr).argmax(1).numpy() == yref).mean())
        if acc > best:
            best, wait = acc, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(xe), 1).numpy()


class DegenerateTable(RuntimeError):
    def __init__(self, msg, labels):
        super().__init__(msg)
        self.labels = labels


def run_task(task: dict) -> list[dict]:
    """Evaluate one prepared table and consumer across model seeds and return the result rows."""
    set_threads(task["threads"])
    import numpy as np
    from sklearn.metrics import f1_score
    from posttrain.tabpfn_lane.common import balanced_correctness
    blob, split = get_split(task["dataset"], task["seed"], task["max_rows"], task["reference_rows"],
                            task["data_root"])
    frame, y, w, aligned = read_prepared(Path(task["path"]), split, blob.label_column)
    truth = np.asarray(split.test_y).astype(str)
    rows = []
    for ms in task["model_seeds"]:
        base = {"dataset": task["dataset"], "rho": task["rho"], "seed": task["seed"], "method": task["method"],
                "consumer": task["consumer"], "model_seed": ms, "n_rows_table": len(frame),
                "n_kept": int((w > 0).sum()), "n_downweighted": int(((w > 0) & (w < 1)).sum()),
                "n_test": len(truth), "n_ref": len(split.reference_df), "source": task["path"],
                "align_ok": aligned}
        t0 = time.time()
        try:
            try:
                y_pred, proba, labels, n_support = fit_predict(task["consumer"], ms, task["threads"], frame, y, w,
                                                               split, blob.label_column)
                status, err = "ok", ""
            except DegenerateTable as exc:
                # Predict the majority retained class or the test majority when no records remain.
                lab = np.asarray(exc.labels).astype(str)
                vals, cnt = np.unique(lab, return_counts=True) if lab.size else np.unique(truth, return_counts=True)
                major = vals[int(np.argmax(cnt))]
                y_pred = np.full(len(truth), major)
                labels = np.array([major])
                proba = np.ones((len(truth), 1), dtype=float)
                n_support, status, err = int(lab.size), "degenerate", str(exc)
            correct = (np.asarray(y_pred).astype(str) == truth).astype(float)
            row = {**base, "test_acc": round(float(correct.mean()), 6),
                   "balanced_acc": round(balanced_correctness(correct, truth), 6),
                   "macro_f1": round(float(f1_score(truth, np.asarray(y_pred).astype(str), average="macro",
                                                    zero_division=0)), 6),
                   "n_support": n_support,
                   "n_classes_train": int(len(np.unique(np.asarray(y).astype(str)[w > 0]))),
                   "fit_seconds": round(time.time() - t0, 2), "status": status, "error": err}
            pdir = Path(task["out_dir"]) / "preds" / task["dataset"] / f"seed{task['seed']}" / task["method"]
            pdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pdir / f"{task['consumer']}_ms{ms}.npz", y_true=truth.astype(str),
                                y_pred=np.asarray(y_pred).astype(str), proba=np.asarray(proba, dtype=np.float32),
                                proba_labels=np.asarray(labels).astype(str))
        except Exception as exc:  # noqa: BLE001
            row = {**base, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                   "fit_seconds": round(time.time() - t0, 2)}
            traceback.print_exc()
        rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--roots", nargs="+", required=True, help="artifact roots to search for */rho*/seed*/*/train.csv")
    p.add_argument("--data_root", default=str(REPO / "data"))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--consumers", nargs="+", default=list(ALL_CONSUMERS[:7]))
    p.add_argument("--model_seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--max_rows", type=int, default=2000)
    p.add_argument("--reference_rows", type=int, default=500)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--verify_only", action="store_true")
    args = p.parse_args()
    set_threads(args.threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    found = discover(args.roots, set(args.datasets or []), set(args.methods or []))
    print(f"discovered {len(found)} prepared tables", flush=True)

    # Compare each clean table with the reconstructed training partition.
    cells = sorted({(k[0], k[1], k[2]) for k in found})
    check_rows = []
    for ds, rho, seed in cells:
        blob, split = get_split(ds, seed, args.max_rows, args.reference_rows, args.data_root)
        clean_path = found.get((ds, rho, seed, "clean"))
        nofix_path = found.get((ds, rho, seed, "nofix"))
        ok_clean = verify_clean_alignment(clean_path, split) if clean_path else None
        n_nofix = None
        if nofix_path:
            import pandas as pd
            n_nofix = len(pd.read_csv(nofix_path, dtype=str, keep_default_na=False))
        check_rows.append({"dataset": ds, "rho": rho, "seed": seed, "n_train": len(split.train_df),
                           "n_ref": len(split.reference_df), "n_test": len(split.test_y),
                           "clean_table_matches_split": ok_clean, "nofix_rows": n_nofix})
        print(f"split {ds} seed{seed}: train {len(split.train_df)} ref {len(split.reference_df)} "
              f"test {len(split.test_y)} clean_match={ok_clean} nofix_rows={n_nofix}", flush=True)
        if ok_clean is False:
            raise SystemExit(f"rebuilt split does not reproduce the clean prepared table of {ds} seed {seed}")
    with (out_dir / "split_check.csv").open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(check_rows[0]))
        wr.writeheader()
        wr.writerows(check_rows)
    if args.verify_only:
        return

    out_csv = out_dir / "transfer_raw.csv"
    seen = set()
    if out_csv.exists():
        with out_csv.open() as h:
            for r in csv.DictReader(h):
                if r["status"] != "failed":
                    seen.add(tuple(str(r[k]) for k in KEY))
    tasks = []
    for (ds, rho, seed, method), path in sorted(found.items()):
        for consumer in args.consumers:
            pending_runs = [ms for ms in args.model_seeds
                    if (ds, str(rho), str(seed), method, consumer, str(ms)) not in seen]
            if pending_runs:
                tasks.append({"dataset": ds, "rho": rho, "seed": seed, "method": method, "consumer": consumer,
                              "model_seeds": pending_runs, "path": str(path), "threads": args.threads,
                              "max_rows": args.max_rows, "reference_rows": args.reference_rows,
                              "data_root": args.data_root, "out_dir": str(out_dir)})
    # Evaluate the eight-estimator TabPFN configuration last.
    order = {c: i for i, c in enumerate(("tabpfn_icl", "tabicl", "catboost", "mlp", "xgboost", "lightgbm",
                                         "logreg", "tabpfn_icl_e8"))}
    tasks.sort(key=lambda t: (order.get(t["consumer"], 99), t["dataset"], t["method"]))
    print(f"{len(tasks)} tasks to run", flush=True)
    new = not out_csv.exists() or out_csv.stat().st_size == 0
    with out_csv.open("a", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            wr.writeheader()
            h.flush()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_task, t): t for t in tasks}
            done = 0
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    rows = fut.result()
                except Exception as exc:  # noqa: BLE001
                    rows = [{**{k: t[k] for k in ("dataset", "rho", "seed", "method", "consumer")},
                             "model_seed": ms, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                            for ms in t["model_seeds"]]
                for r in rows:
                    wr.writerow(r)
                h.flush()
                done += 1
                accs = ",".join(str(r.get("test_acc", "")) for r in rows)
                print(f"[{done}/{len(tasks)}] {t['dataset']} s{t['seed']} {t['method']} {t['consumer']} "
                      f"acc={accs} status={','.join(r['status'] for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
