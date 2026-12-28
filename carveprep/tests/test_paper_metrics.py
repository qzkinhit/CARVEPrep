"""Check metrics for integer class counts and tied detection scores."""
import numpy as np
import pandas as pd
import pytest

from posttrain.tabpfn_lane.f3_blindness_watershed import score_order
from tools.tep_balanced_accuracy_summary import balanced_from_counts


def test_tep_balanced_accuracy_uses_hits_before_averaging():
    run = pd.Series(dict(n_test=290, test_acc=0.8793, balanced_acc=0.5345,
                         test_counts='{"0": 29, "1": 261}', pred_counts='{"0": 12, "1": 278}'))
    balanced = balanced_from_counts(run)
    assert balanced == pytest.approx((3 / 29 + 252 / 261) / 2)
    assert f'{(1 + balanced) / 3:.3f}' == '0.511'
    assert balanced_from_counts(run.drop(['pred_counts', 'test_counts'])) == balanced


def test_tep_external_repairs_use_correct_counts():
    run = pd.Series(dict(n_test=290, test_correct=270, test_counts='{"0": 29, "1": 261}',
                         correct_counts='{"0": 29, "1": 241}'))
    assert balanced_from_counts(run) == pytest.approx((1 + 241 / 261) / 2)
    run['test_correct'] = 271
    with pytest.raises(ValueError, match='Inconsistent class hit counts'):
        balanced_from_counts(run)


def test_dependency_cutoff_order():
    scores = np.array([0.2, 0.9, 0.9, 0.8, 0.9])
    assert score_order(scores).tolist() == [1, 2, 4, 3, 0]
    scores = np.random.default_rng(0).integers(0, 4, 252)
    order = score_order(scores)
    assert np.array_equal(np.sort(order), np.arange(len(scores)))
    assert np.array_equal(scores[order], np.sort(scores)[::-1])
