"""Probe context sampling reaches the real splitter without changing adoption inputs."""
from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from carveprep.config import CARVEPrepConfig
from carveprep.core.adoption.icl_probe import finetune_rowscores
from carveprep.training.finetune_data import RecordingSplitter


@pytest.mark.parametrize("final_sampling", [False, True])
@pytest.mark.parametrize("probe_sampling", [None, False, True])
def test_probe_sampling_reaches_weighted_splitter_without_reference_training(
        monkeypatch, final_sampling, probe_sampling):
    frame = pd.DataFrame({"x": np.arange(80), "label": ["a", "b"] * 40})
    reference = pd.DataFrame({"x": [100, 101, 102, 103], "label": ["a", "b", "a", "b"]})
    weights = np.concatenate([np.zeros(20), np.full(30, .25), np.ones(30)])
    cfg = CARVEPrepConfig(seed=7, device="cpu", probe_seeds=2,
                         context_sampling=final_sampling, early_stop_patience=3)
    if probe_sampling is not None:
        cfg = cfg.with_updates(probe_context_sampling=probe_sampling)
    enabled = probe_sampling is True
    init_state = {"sentinel": object()}
    calls = []
    backend = ModuleType("carveprep.training.finetune_loop")

    def fit(training, config, validation, lora, seed, init_state=None):
        assert validation is None, "the scoring reference must not select probe checkpoints"
        assert config.early_stop_patience == 0
        assert config.context_sampling is enabled
        assert lora is False
        np.testing.assert_array_equal(training.sample_weight, weights[weights > 0])
        assert len(training.X) == 60, "deleted records must stay outside the probe"
        splitter = RecordingSplitter(config.finetune_query_fraction,
                                     training.sample_weight if config.context_sampling else None,
                                     seed=seed)
        splitter(training.X.to_numpy(), training.y)
        context, query = splitter.last
        assert not np.intersect1d(context, query).size
        if enabled:
            assert len(context) < len(training.X) - len(query)
            assert all(np.sum(training.y[context] == label) >= 2 for label in ("a", "b"))
        else:
            assert len(context) == len(training.X) - len(query)
        calls.append((seed, init_state))
        return len(calls)

    row_scores = [np.array([1., 0., 1., 0.]), np.array([1., 1., 0., 0.])]

    def score(outcome, support, labels, query, truth):
        np.testing.assert_array_equal(truth, reference.label.to_numpy())
        assert len(query) == len(reference)
        return row_scores[outcome - 1].copy()

    backend.finetune_tabpfn = fit
    backend.icl_rowscores = score
    monkeypatch.setitem(sys.modules, "carveprep.training.finetune_loop", backend)
    trace = {}
    result = finetune_rowscores(cfg, frame, weights, reference, "label", ["x"],
                               init_state=init_state, trace=trace)
    np.testing.assert_array_equal(result, np.array([1., .5, .5, 0.]))
    assert calls == [(7, init_state), (108, init_state)]
    assert trace["context_sampling"] is enabled
    assert trace["seeds"] == [7, 108]
    for observed, expected in zip(trace["runs"], row_scores):
        np.testing.assert_array_equal(observed, expected)
    assert cfg.context_sampling is final_sampling, "probe construction must not mutate final settings"
    assert cfg.early_stop_patience == 3
    assert cfg.switch_margin == .01 and cfg.bootstrap_p_beat == .9


def test_sampling_flag_survives_single_run_racing_call(monkeypatch):
    frame = pd.DataFrame({"x": np.arange(20), "label": ["a", "b"] * 10})
    cfg = CARVEPrepConfig(seed=11, probe_seeds=3, probe_context_sampling=True)
    backend = ModuleType("carveprep.training.finetune_loop")
    seen = []

    def fit(training, config, validation, lora, seed, init_state=None):
        seen.append((config.context_sampling, seed, validation))
        return None

    backend.finetune_tabpfn = fit
    backend.icl_rowscores = lambda *args: np.ones(len(frame))
    monkeypatch.setitem(sys.modules, "carveprep.training.finetune_loop", backend)
    trace = {}
    scores = finetune_rowscores(cfg, frame, np.ones(len(frame)), frame, "label", ["x"],
                               runs=1, first_run=2, trace=trace)
    assert seen == [(True, 213, None)]
    np.testing.assert_array_equal(scores, np.ones(len(frame)))
    assert trace["seeds"] == [213]
    assert trace["context_sampling"] is True
