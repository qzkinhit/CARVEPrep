"""Run Jellyfish locally or on a remote GPU host."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "Jellyfish"
WORKER = Path(__file__).resolve().parent / "jellyfish_worker.py"

HOST = os.environ.get("JELLYFISH_HOST")
GPU = os.environ.get("JELLYFISH_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
MODEL = os.environ.get("JELLYFISH_MODEL", "NECOUDBFM/Jellyfish-7B")
HF_HOME = os.environ.get("JELLYFISH_HF_HOME")
REMOTE_ROOT = os.environ.get("JELLYFISH_REMOTE_ROOT")
REMOTE_PYTHON = os.environ.get("JELLYFISH_PYTHON", "python")
REPO_COPY = os.environ.get("JELLYFISH_REPO", "")


def _run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                               check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {cmd[0]} ...\n"
                           f"{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}")
    return completed


def jellyfish(dirty: pd.DataFrame, reference_frame: pd.DataFrame, name: str = "table",
              fds: list | None = None, label_column: str | None = None,
              timeout: int = 3600) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Return the repaired table, detection mask and worker report."""
    import socket
    local = not HOST or HOST == "local" or socket.gethostname() == HOST
    if not local:
        if not REMOTE_ROOT:
            raise ValueError("Set JELLYFISH_REMOTE_ROOT for remote execution")
        remote_work = f"{REMOTE_ROOT}/{name}_{int(time.time())}_{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="jellyfish_") as folder:
        work = Path(folder)
        dirty.to_csv(work / "dirty.csv", index=False)
        reference_frame.to_csv(work / "reference.csv", index=False)
        (work / "fds.json").write_text(json.dumps([list(pair) for pair in (fds or [])]))
        (work / "meta.json").write_text(json.dumps({"name": name,
                                                    "label_column": label_column}))
        if not local:
            _run(["ssh", HOST, "mkdir", "-p", shlex.quote(remote_work)], timeout=60)
        try:
            if local:
                remote_work = str(work)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": GPU}
                if HF_HOME:
                    env["HF_HOME"] = HF_HOME
                completed = subprocess.run(
                    [sys.executable, str(WORKER), "--work", str(work), "--model", MODEL],
                    capture_output=True, text=True, timeout=timeout, check=False, env=env)
                if completed.returncode != 0:
                    raise RuntimeError(f"worker failed ({completed.returncode}):\n"
                                       f"{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}")
            else:
                _run(["scp", "-q", str(work / "dirty.csv"), str(work / "reference.csv"),
                      str(work / "fds.json"), str(work / "meta.json"), str(WORKER),
                      f"{HOST}:{remote_work}/"], timeout=300)
                command = (
                    (f"HF_HOME={shlex.quote(HF_HOME)} " if HF_HOME else "") +
                    (f"PYTHONPATH={shlex.quote(REPO_COPY)} " if REPO_COPY else "") +
                    f"CUDA_VISIBLE_DEVICES={shlex.quote(GPU)} "
                    f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(remote_work + '/jellyfish_worker.py')} "
                    f"--work {shlex.quote(remote_work)} --model {shlex.quote(MODEL)}"
                )
                _run(["ssh", HOST, command], timeout=timeout)
                _run(["scp", "-q", f"{HOST}:{remote_work}/repaired.csv",
                      f"{HOST}:{remote_work}/flagged.npy", f"{HOST}:{remote_work}/report.json",
                      str(work) + "/"], timeout=300)
        finally:
            if not local:
                subprocess.run(["ssh", HOST, "rm", "-rf", shlex.quote(remote_work)],
                               capture_output=True, timeout=60, check=False)
        repaired = pd.read_csv(work / "repaired.csv", dtype=str, keep_default_na=False)
        flagged = np.load(work / "flagged.npy")
        report = json.loads((work / "report.json").read_text())
    assert repaired.shape == dirty.shape, f"worker returned {repaired.shape}, expected {dirty.shape}"
    assert flagged.shape == dirty.shape, f"worker flagged {flagged.shape}, expected {dirty.shape}"
    return repaired, flagged.astype(bool), report
