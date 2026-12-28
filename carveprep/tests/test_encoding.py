"""Check the shared encoding of continuous and categorical columns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carveprep.utils.encoding import is_numeric_column, ordinal_encode


def test_numeric_column_passes_through_in_order():
    train = pd.DataFrame({"x": ["10.5", "3", "7", "1,000"], "c": ["a", "b", "a", "c"]})
    test = pd.DataFrame({"x": ["2", "3791k"], "c": ["c", "zzz"]})
    enc_train, enc_test = ordinal_encode(train.astype(str), test.astype(str))
    assert np.allclose(enc_train[:, 0], [10.5, 3.0, 7.0, 1000.0])
    assert enc_test[0, 0] == 2.0
    assert enc_test[1, 0] == np.median([10.5, 3.0, 7.0, 1000.0])   # Treat the malformed number as missing.
    assert enc_train[0, 1] == enc_train[2, 1] and enc_train[0, 1] != enc_train[1, 1]
    assert enc_test[0, 1] == enc_train[3, 1]                         # shared vocabulary across frames


def test_categorical_numbers_with_letters_stay_categorical():
    frame = pd.DataFrame({"code": ["AA-1", "AA-2", "BB-1", "AA-1"]})
    assert not is_numeric_column(frame["code"])
    (enc,) = ordinal_encode(frame.astype(str))
    assert enc[0, 0] == enc[3, 0] and len(set(enc[:, 0])) == 3


def test_mostly_numeric_column_with_missing_tokens_is_numeric():
    frame = pd.DataFrame({"v": ["1", "2", "empty", "4", "5", "", "7", "8", "9", "10"]})
    assert is_numeric_column(frame["v"])
    (enc,) = ordinal_encode(frame.astype(str))
    assert enc[0, 0] == 1.0 and enc[9, 0] == 10.0
