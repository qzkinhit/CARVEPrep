"""Register the data files, labels and feature settings for CARVEPrep datasets."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"          # Root directory for dataset files.

# task_type: "classification" | "regression"
DATASETS_CONFIG: dict[str, dict] = {
    "hospitals": {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": "Condition", "task_type": "classification",
        "index_column": "index", "exclude_columns": [], "feature_columns": "auto",
        "rules_file": "rules.txt",
        "description": "Hospital quality records (13 dependencies, for example HospitalName->City).",
    },
    "flights": {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": "arrival_delay_bucket", "task_type": "classification",
        "index_column": "index", "exclude_columns": [], "feature_columns": "auto",
        "rules_file": "rules.txt",
        "description": "Flight schedule/status records (flight->time FDs).",
    },
    "beers": {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": "style", "task_type": "classification",
        "index_column": "index",
        "exclude_columns": ["id", "beer_name", "brewery_id", "brewery_name", "city", "state"],
        "feature_columns": ["ounces", "abv", "ibu"], "rules_file": "rules.txt",
        "description": "Craft beers (style predicted from ounces, abv and ibu, no dependencies).",
    },
    "breast_cancer": {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": "class", "task_type": "classification",
        "index_column": "index", "exclude_columns": [],
        "feature_columns": [
            "Clump Thickness", "Uniformity of Cell Size", "Uniformity of Cell Shape",
            "Marginal Adhesion", "Single Epithelial Cell Size", "Bare Nuclei",
            "Bland Chromatin", "Normal Nucleoli", "Mitoses",
        ],
        "rules_file": "rules.txt",
        "description": "Wisconsin breast cancer (numeric, statistical errors).",
    },
    "adult": {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": "income", "task_type": "classification",
        "index_column": "index", "exclude_columns": [],
        "feature_columns": [
            "age", "workclass", "fnlwgt", "education", "educational_num",
            "marital_status", "occupation", "relationship", "race", "gender",
            "capital_gain", "capital_loss", "hours_per_week", "native_country",
        ],
        "rules_file": "rules.txt",
        "description": "UCI Adult census income (education->educational_num FD).",
    },
    "tax": {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": "marital_status", "task_type": "classification",
        "index_column": "index", "exclude_columns": ["f_name", "l_name", "phone"],
        "feature_columns": "auto", "rules_file": "rules.txt",
        "description": "Tax records (zip->city, zip->state, area_code->state).",
    },
    "tax10k": {
        "dirty_file": "dirty_index.csv", "clean_file": "clean_index.csv",
        "label_column": "marital_status", "task_type": "classification",
        "index_column": "index", "exclude_columns": ["f_name", "l_name", "phone"],
        "feature_columns": "auto", "rules_file": "rules.txt",
        "description": "Tax 10k scale variant: first 10,000 records of the 200k source "
                       "(entity-unique; every prefix is a self-contained scale point).",
    },
    # Sequential fault classification
    "tep": {
        "loader": "tep", "default_record": "fault01",
        "label_column": "anomaly", "task_type": "classification",
        "is_timeseries": True, "has_clean": False,
        "description": "Tennessee Eastman process, 41 measured and 11 manipulated variables, binary fault label.",
    },
}

# Use these dependencies when the rules file has no FD section.
FALLBACK_FDS: dict[str, list[tuple[str, str]]] = {
    "hospitals": [("ZipCode", "City"), ("ZipCode", "State"),
                  ("ZipCode", "CountyName"), ("PhoneNumber", "ZipCode")],
    "flights": [("flight", "act_dep_time"), ("flight", "act_arr_time"),
                ("flight", "sched_dep_time"), ("flight", "sched_arr_time")],
    "beers": [("brewery_id", "brewery_name")],
    "breast_cancer": [],
    "adult": [("education", "educational_num")],
    "tax": [("zip", "city"), ("zip", "state"), ("area_code", "state")],
    "tax10k": [("zip", "city"), ("zip", "state"), ("area_code", "state")],
}

TABULAR_DATASETS = [n for n, c in DATASETS_CONFIG.items() if "loader" not in c]
TIMESERIES_DATASETS = [n for n, c in DATASETS_CONFIG.items() if "loader" in c]
ALL_DATASETS = list(DATASETS_CONFIG.keys())


def get_config(name: str) -> dict:
    """Return the registry entry of a dataset, raising on an unknown name."""
    if name not in DATASETS_CONFIG:
        raise KeyError(f"unknown dataset {name!r}; choices: {ALL_DATASETS}")
    return DATASETS_CONFIG[name]


def is_timeseries(name: str) -> bool:
    """True when the dataset is sequential (spike channel and interpolation policies apply)."""
    return bool(get_config(name).get("is_timeseries", False))
