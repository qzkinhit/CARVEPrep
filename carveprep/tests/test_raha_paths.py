"""Check the worker directory for TEP dataset names containing a slash."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest


@pytest.mark.parametrize("name", ["tep/fault01", "tep/fault04"])
@pytest.mark.parametrize("workers", [None, "2"])
def test_worker_bridge_handles_record_name_and_cleans_temp_files(tmp_path, monkeypatch, name, workers):
    package = tmp_path / "raha"
    package.mkdir()
    (package / "__init__.py").write_text('''
import tempfile
import os
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
class Detection:
    def run(self, specification):
        if "RAHA_WORKERS" in os.environ:
            assert multiprocessing.Pool.keywords["processes"] == int(os.environ["RAHA_WORKERS"])
        folder = Path(specification["path"]).parent
        assert Path.cwd() == folder
        assert Path(tempfile.gettempdir()) == folder
        bridge = Path(tempfile.gettempdir()) / (specification["name"] + "-bridge.csv")
        assert bridge.parent == folder
        bridge.write_text("bridge")
        return {(0, 0): "error"}
class Dataset:
    def __init__(self, specification):
        self.specification = specification
dataset = SimpleNamespace(Dataset=Dataset)
class Correction:
    def run(self, dataset):
        if "RAHA_WORKERS" in os.environ:
            assert self.NUM_WORKERS == int(os.environ["RAHA_WORKERS"])
        return {(0, 0): "fixed"}
''')
    if workers is None:
        monkeypatch.delenv("RAHA_WORKERS", raising=False)
    else:
        monkeypatch.setenv("RAHA_WORKERS", workers)
    monkeypatch.setenv("RAHA_VENV", str(Path(sys.executable).parent.parent))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    path = Path(__file__).resolve().parents[2] / "benchmark/Methods/RahaBaran/raha_baran.py"
    spec = importlib.util.spec_from_file_location("test_raha_bridge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    original_run = subprocess.run

    def record_run(*args, **kwargs):
        calls.append(kwargs["cwd"])
        return original_run(*args, **kwargs)

    monkeypatch.setattr(module.subprocess, "run", record_run)
    dirty = pd.DataFrame({"feature": ["bad", "good"], "label": ["0", "1"]})
    repaired, detected, report = module.raha_baran(dirty, dirty, name=name)
    assert repaired.iloc[0, 0] == "fixed" and detected[0, 0]
    assert report["dataset"] == name
    assert report["workers"] == (None if workers is None else int(workers))
    assert len(calls) == 1 and not calls[0].exists()
