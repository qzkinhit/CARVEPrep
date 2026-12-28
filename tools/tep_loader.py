"""Load Tennessee Eastman Process sensor sequences and fault labels."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from carveprep.utils.contracts import DatasetBlob
from tools.datasets_config import DATA_ROOT

LABEL_COLUMN = "anomaly"
SENSOR_COLUMNS = [f"xmeas_{index}" for index in range(1, 42)] + [f"xmv_{index}" for index in range(1, 12)]


def tep_dir(data_root: Path | None = None) -> Path:
    """Directory holding the TEP record csv files."""
    return (data_root or DATA_ROOT) / "tep"


def list_tep_records(data_root: Path | None = None) -> list[str]:
    """List the fault sequences in the dataset directory."""
    return [f.stem for f in sorted(tep_dir(data_root).glob("fault*.csv"))]


def load_tep_frame(record: str, data_root: Path | None = None) -> pd.DataFrame:
    """Read one TEP record csv: 52 process variables plus the binary fault label."""
    path = tep_dir(data_root) / f"{record}.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing TEP record {path}; available: {list_tep_records(data_root)}")
    return pd.read_csv(path).reset_index(drop=True)


def make_anomaly_task(record: str, data_root: Path | None = None) -> DatasetBlob:
    """Binary fault-classification blob from one TEP record."""
    df = load_tep_frame(record, data_root)
    features = [c for c in SENSOR_COLUMNS if c in df.columns]
    return DatasetBlob(
        name=f"tep/{record}", dirty=df, clean=None, fds=[],
        label_column=LABEL_COLUMN, task_type="classification", feature_columns=features,
        domain={}, config={"is_timeseries": True, "has_clean": False, "record": record,
                           "description": f"TEP {record}: 52 process variables, "
                                          f"{int(df[LABEL_COLUMN].sum())}/{len(df)} faulty samples."},
    )
