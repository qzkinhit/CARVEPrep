"""Check feature-error eligibility in F1 and calibration."""
import numpy as np
import pandas as pd

from carveprep.detectors.error_injector import hostable, inject_mixture
from posttrain.tabpfn_lane.common import hostable as lane_hostable


def test_no_dependencies_are_invented_for_text_tables():
    frame = pd.DataFrame({"a": ["one", "two"], "b": ["red", "blue"]})
    requested = {"fd_violation": .3, "typo": .3, "missing": .3}
    expected = {"typo": .3, "missing": .3}
    assert hostable(requested, frame, []) == lane_hostable(requested, frame, []) == expected
    assert "fd_violation" in requested


def test_numeric_strings_have_no_character_errors_or_feature_fds_to_labels():
    frame = pd.DataFrame({"a": ["1", "2", "3"], "b": ["7", "7", "7"]})
    requested = {"fd_violation": .3, "typo": .3, "missing": .3}
    assert hostable(requested, frame, [("a", "label"), ("a", "b")]) == {"missing": .3}


def test_mixture_uses_only_applicable_feature_dependencies():
    frame = pd.DataFrame({"a": np.arange(40), "b": np.tile(["red", "blue"], 20)})
    spec = {"fd_violation": .4}
    valid = [("a", "b")]
    mixed = [("a", "label"), ("absent", "b"), *valid]
    actual, mask = inject_mixture(frame, hostable(spec, frame, mixed), 0, mixed)
    expected, expected_mask = inject_mixture(frame, spec, 0, valid)
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(mask, expected_mask)
    assert mask["b"].sum() == 16 and not mask["a"].any()
