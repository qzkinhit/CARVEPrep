"""Pair each error-rate measurement with the corresponding NoFix score."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {"adult": 1, "beers": 0, "breast_cancer": 0,
            "flights": 1, "hospitals": 0, "tax": 0}
NAMES = ["Adult", "Beers", "Breast Cancer", "Flights", "Hospitals", "Tax"]
SHORT = ["Ad", "Be", "BC", "Fl", "Ho", "Tax"]
RHOS = [0., .1, .2, .3, .4, .5]
CONSUMERS = ["train_set", "support_set"]
STRATEGIES = ["nofix", "clean", "carveprep", "prior_only", "structural_only"]
KEYS = ["dataset", "consumer", "error_type", "rho", "seed", "strategy"]
PAIRS = KEYS[:-1]

def expected_keys(scope: str) -> set[tuple]:
    return {
        (dataset, consumer, error_type, rho, seed, strategy)
        for dataset, seed in DATASETS.items()
        for consumer in CONSUMERS
        for error_type in (["mixture", "label_noise"] if scope == "all"
                           and dataset in ("beers", "breast_cancer") else ["mixture"])
        for rho in (RHOS[1:] if error_type == "label_noise" else RHOS)
        for strategy in STRATEGIES
    }


def load_grid(source: Path, scope: str) -> pd.DataFrame:
    paths = sorted(source.glob("*.csv"))
    if not paths:
        raise ValueError(f"No raw CSV files in {source}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = set(KEYS + ["test_acc", "status"]) - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        frame["source_file"] = path.name
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    if scope == "mixture":
        raw = raw[raw.error_type == "mixture"].copy()
    for column in ("rho", "seed"):
        raw[column] = pd.to_numeric(raw[column], errors="raise")
    observed = set(raw[KEYS].itertuples(index=False, name=None))
    expected = expected_keys(scope)
    extra = observed - expected
    if extra:
        raise ValueError(f"Unexpected result keys ({len(extra)}): {sorted(extra, key=str)[:8]}")
    accepted = raw[raw.status.isin(["ok", "degenerate"])].copy()
    duplicate = accepted.duplicated(KEYS, keep=False)
    if duplicate.any():
        raise ValueError("Ambiguous measured duplicates: " +
                         accepted.loc[duplicate, KEYS + ["source_file"]].to_json(orient="records"))
    accepted_keys = set(accepted[KEYS].itertuples(index=False, name=None))
    missing = expected - accepted_keys
    if missing:
        raise ValueError(f"Missing measured cells ({len(missing)}): {sorted(missing, key=str)[:12]}")
    accepted["test_acc"] = pd.to_numeric(accepted.test_acc, errors="raise")
    if not (np.isfinite(accepted.test_acc) & accepted.test_acc.between(0, 1)).all():
        raise ValueError("Measured test_acc must be finite and within [0, 1]")
    baseline = accepted[accepted.strategy == "nofix"][PAIRS + ["test_acc"]]
    paired = accepted.merge(baseline.rename(columns={"test_acc": "nofix_acc"}),
                            on=PAIRS, validate="many_to_one")
    paired["gain_nofix_pp"] = 100 * (paired.test_acc - paired.nofix_acc)
    return paired
