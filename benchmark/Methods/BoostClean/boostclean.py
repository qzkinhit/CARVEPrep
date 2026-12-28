"""Run BoostClean in a separate Python environment and read the repaired rows."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

NAME = "BoostClean"
BOOSTING_ROUNDS = 5                    # boosting iterations
WORKER = Path(__file__).resolve().parent / "boostclean_worker.py"

_VENV = os.environ.get("RAHA_VENV", "")
if not _VENV:
    raise ImportError("BoostClean runs in the isolated environment: "
                      "export RAHA_VENV=/path/to/venv (the raha environment with gensim installed)")
INTERPRETER = Path(_VENV) / "bin" / "python"
if not INTERPRETER.exists():
    raise ImportError(f"RAHA_VENV={_VENV} has no interpreter at {INTERPRETER}")


def boostclean(dirty: pd.DataFrame, label_column: str, name: str = "table",
               rounds: int = BOOSTING_ROUNDS, timeout: int = 3600) -> tuple[pd.DataFrame, dict]:
    """Run BoostClean in the isolated environment and read the repaired table back."""
    with tempfile.TemporaryDirectory(prefix="boostclean_") as folder:
        work = Path(folder)
        dirty.to_csv(work / "dirty.csv", index=False)
        completed = subprocess.run(
            [str(INTERPRETER), str(WORKER), "--name", name, "--work", str(work),
             "--label", label_column, "--rounds", str(rounds)],
            capture_output=True, text=True, timeout=timeout, check=False, cwd=work)
        if completed.returncode != 0:
            raise RuntimeError(f"boostclean worker failed ({completed.returncode}):\n"
                               f"{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}")
        repaired = pd.read_csv(work / "repaired.csv", dtype=str, keep_default_na=False)
        report = json.loads((work / "report.json").read_text())
    # Allow for deleted training rows in the output.
    assert repaired.shape[1] == dirty.shape[1] and len(repaired) <= len(dirty), \
        f"worker returned {repaired.shape} from {dirty.shape}"
    report["n_dropped"] = len(dirty) - len(repaired)
    return repaired, report
