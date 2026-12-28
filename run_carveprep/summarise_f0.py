"""Check whether each pair of F0 measures distinguishes the four uniform strategies."""
from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path

import pandas as pd

from posttrain.tabpfn_lane.f0_state_screening import AXES, EXTREMES, admissible_pair

NEW_AXIS = "residual_error_mass_all"
GROUP_KEYS = ("dataset", "seed", "rho", "stage")
_FEATURE_COUNT = re.compile(r"(\d+)\s+feature columns")


def feature_count(dataset: str, data_root: Path) -> int:
    """Feature column count of a dataset, read from the ``N feature columns`` line of its README."""
    readme = data_root / dataset / "README.md"
    found = _FEATURE_COUNT.search(readme.read_text(encoding="utf-8"))
    assert found, f"{readme} states no feature column count"
    return int(found.group(1))


def fill_residual_error_mass_all(frame: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    """Compute ``residual_error_mass_all`` from the stored fields if absent."""
    if NEW_AXIS in frame.columns and frame[NEW_AXIS].notna().all():
        return frame
    filled = frame.copy()
    features = filled["dataset"].map(lambda name: float(feature_count(str(name), data_root)))
    derived = ((filled["residual_error_mass"] * features
                + (1.0 - filled["label_purity"]) * filled["sample_retention"]) / (features + 1.0))
    filled[NEW_AXIS] = derived if NEW_AXIS not in filled.columns else filled[NEW_AXIS].fillna(derived)
    return filled


def admissibility(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per screening cell and axis pair, carrying the admissibility verdict of that pair."""
    keys = [key for key in GROUP_KEYS if key in frame.columns]
    anchors = frame[frame["strategy"].isin(EXTREMES)]
    assert not anchors.empty, "the csv holds no extreme-strategy rows, so no pair can be judged"
    axes = [axis for axis in AXES if axis in frame.columns]
    rows = []
    for values, group in anchors.groupby(keys, dropna=False):
        ordered = group.drop_duplicates("strategy").set_index("strategy").reindex(EXTREMES).reset_index()
        cell = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        for axis_x, axis_y in combinations(axes, 2):
            rows.append({**cell, "axis_x": axis_x, "axis_y": axis_y,
                         "admissible": admissible_pair(ordered, axis_x, axis_y)})
    return pd.DataFrame(rows)


def main() -> int:
    """Write the axis-pair admissibility table of every F0 csv under ``--raw``."""
    parser = argparse.ArgumentParser(description="F0 axis-pair admissibility summary.")
    parser.add_argument("--raw", required=True, help="an F0 raw csv or a directory holding them")
    parser.add_argument("--out", required=True, help="csv the verdict table is written to")
    parser.add_argument("--data", default="data", help="dataset root holding <name>/README.md")
    args = parser.parse_args()
    raw = Path(args.raw)
    paths = sorted(raw.rglob("*.csv")) if raw.is_dir() else [raw]
    assert paths, f"no csv under {raw}"
    tables = []
    for path in paths:
        frame = pd.read_csv(path)
        if frame.empty or "strategy" not in frame.columns:
            print(f"{path.name}: no screening rows, skipped", flush=True)
            continue
        table = admissibility(fill_residual_error_mass_all(frame, Path(args.data)))
        table.insert(0, "source", path.name)
        tables.append(table)
    assert tables, f"no F0 screening rows under {raw}"
    verdicts = pd.concat(tables, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    verdicts.to_csv(args.out, index=False)
    always = verdicts.groupby(["axis_x", "axis_y"])["admissible"].all()
    print(f"wrote {args.out}: {len(verdicts)} verdicts over {verdicts['source'].nunique()} csv files")
    for (axis_x, axis_y), ok in always.items():
        if ok:
            print(f"  admissible everywhere: {axis_x} x {axis_y}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
