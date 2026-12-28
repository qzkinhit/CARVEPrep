"""F1 grid and consumer diagnostics."""
import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from carveprep.utils.contracts import DatasetBlob


def test_f1_passes_fraction_grid_and_consumer_diagnostics(tmp_path, monkeypatch):
    from posttrain.tabpfn_lane import f1_necessity_slope as driver

    frame = pd.DataFrame({"feature": np.arange(100), "label": ["a", "b"] * 50})
    blob = DatasetBlob(name="tiny", dirty=frame, clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=["feature"])
    split = SimpleNamespace(train_df=frame.iloc[:60].copy(), reference_df=frame.iloc[60:80].copy(),
                            test_X=frame[["feature"]].iloc[80:], test_y=frame.label.iloc[80:].to_numpy())
    dirty = split.train_df.copy()
    dirty.iloc[0, 0] = -1
    dirty.iloc[1, 1] = "a"
    truth = dirty.to_numpy() != split.train_df.to_numpy()
    monkeypatch.setattr(driver, "load_blob", lambda *args: blob)
    monkeypatch.setattr(driver, "build_split", lambda *args: split)
    monkeypatch.setattr(driver, "make_adapter", lambda *args: object())
    monkeypatch.setattr(driver, "inject_training", lambda *args: (dirty, truth))
    captured = []

    def strategy(ctx):
        captured.append(ctx.cfg)
        ctx.info["chosen_policy"] = "nofix"
        return dirty, dirty.label.to_numpy(), np.ones(len(dirty))

    def score(*args, diagnostics):
        diagnostics["balanced_acc"] = .75
        return .8

    monkeypatch.setitem(driver.STRATEGIES, "carveprep", strategy)
    monkeypatch.setattr(driver, "finetune_accuracy", score)
    monkeypatch.setattr(driver, "icl_accuracy", score)
    output = tmp_path / "f1.csv"
    monkeypatch.setattr("sys.argv", ["f1", "--datasets", "tiny", "--seeds", "0", "--rhos", "0.4",
                                    "--error_types", "mixture", "--strategies", "carveprep",
                                    "--consumers", "train_set", "support_set", "--device", "cpu",
                                    "--spectrum_fractions", "0.05", "0.1", "0.2", "0.3", "--out", str(output)])
    assert driver.main() == 0
    assert len(captured) == 1
    assert captured[0].extra["spectrum_fractions"] == (.05, .1, .2, .3)
    assert "adoption_trace" not in captured[0].extra
    with output.open(newline="") as handle:
        written = list(csv.DictReader(handle))
    assert {r["consumer"] for r in written} == {"train_set", "support_set"}
    for row in written:
        assert row["status"] == "ok"
        assert float(row["test_acc"]) == .8
        assert float(row["balanced_acc"]) == .75
        assert float(row["actual_cell_error_rate"]) == pytest.approx(2 / 120)
        assert float(row["actual_record_error_rate"]) == pytest.approx(2 / 60)
        assert float(row["actual_label_error_rate"]) == pytest.approx(1 / 60)
