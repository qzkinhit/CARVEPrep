"""Run the Raha detector and Baran corrector in the environment set by ``RAHA_VENV``."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "RahaBaran"
LABELING_BUDGET = 20
WORKER = Path(__file__).resolve().parent / "raha_worker.py"

_VENV = os.environ.get("RAHA_VENV", "")
if not _VENV:
    raise ImportError("Raha+Baran runs in an isolated environment: "
                      "export RAHA_VENV=/path/to/venv_with_raha (pip install raha)")
INTERPRETER = Path(_VENV) / "bin" / "python"
if not INTERPRETER.exists():
    raise ImportError(f"RAHA_VENV={_VENV} has no interpreter at {INTERPRETER}; "
                      "point it at a virtualenv whose bin/python has raha installed")


def raha_baran(dirty: pd.DataFrame, reference_frame: pd.DataFrame, name: str = "table",
               fds: list | None = None, labeling_budget: int | None = None,
               timeout: int = 14400) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Run detection and correction in the isolated environment and read the result back."""
    labeling_budget = int(os.environ.get("RAHA_LABELING_BUDGET", labeling_budget or LABELING_BUDGET))
    with tempfile.TemporaryDirectory(prefix="raha_") as folder:
        work = Path(folder).resolve()
        dirty.to_csv(work / "dirty.csv", index=False)
        reference_frame.to_csv(work / "reference.csv", index=False)
        (work / "fds.json").write_text(json.dumps([list(pair) for pair in (fds or [])]))
        completed = subprocess.run(
            [str(INTERPRETER), str(WORKER), "--name", name, "--work", str(work),
             "--budget", str(labeling_budget)],
            capture_output=True, text=True, timeout=timeout, check=False, cwd=work,
            env={**os.environ, "TMPDIR": str(work)})
        if completed.returncode != 0:
            raise RuntimeError(f"raha worker failed ({completed.returncode}):\n"
                               f"{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}")
        repaired = pd.read_csv(work / "repaired.csv", dtype=str, keep_default_na=False)
        detected = np.load(work / "detected.npy")
        report = json.loads((work / "report.json").read_text())
    assert repaired.shape == dirty.shape, f"worker returned {repaired.shape}, expected {dirty.shape}"
    return repaired, detected.astype(bool), report
