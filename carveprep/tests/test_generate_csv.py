"""The result aggregator preserves experiment boundaries and ignores prepared tables."""
import sys

import pandas as pd

from run_carveprep.generate_csv import main


def test_nested_results_exclude_artifacts_and_existing_output(tmp_path, monkeypatch):
    raw, out = tmp_path / "runs", tmp_path / "runs" / "summary"
    metrics = {"f0": "accuracy", "f2": "test_acc", "f3": "recall_at_budget", "f8": "test_nll"}
    for experiment, metric in metrics.items():
        folder = raw / experiment
        folder.mkdir(parents=True)
        pd.DataFrame({"dataset": ["toy"] * 3, "seed": [0, 1, 2],
                      "method": ["nofix"] * 3, "status": ["ok", "degenerate", "failed"],
                      metric: [0.6, 0.8, 9.0]}).to_csv(folder / "raw.csv", index=False)
    artifact = raw / "f2" / "artifacts" / "toy"
    artifact.mkdir(parents=True)
    pd.DataFrame({"feature": [1], "label": [0]}).to_csv(artifact / "train.csv", index=False)
    pd.DataFrame({"feature": [1]}).to_csv(raw / "unrelated.csv", index=False)
    out.mkdir()
    # Include a raw-schema file in the destination to test its exclusion.
    (out / "old.csv").write_text((raw / "f2" / "raw.csv").read_text())
    monkeypatch.setattr(sys, "argv", ["generate_csv", "--raw", str(raw), "--out", str(out)])
    for _ in range(2):
        assert main() == 0
        assert len(list(out.rglob("*_summary.csv"))) == 4
        for experiment, metric in metrics.items():
            result = pd.read_csv(out / experiment / "raw_summary.csv")
            assert result.loc[0, f"{metric}_mean"] == 0.7
            assert result.loc[0, f"{metric}_count"] == 2
