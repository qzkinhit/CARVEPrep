"""Check that feature errors preserve target labels."""
import numpy as np
import pandas as pd
from posttrain.tabpfn_lane.common import Split, error_spec, inject_training


def test_feature_mixture_excludes_labels_and_preserves_existing_mixture():
    assert 'label_noise' not in error_spec('feature_mixture', .4)
    assert error_spec('mixture', .4)['label_noise'] == .4
    assert error_spec('label_noise', .4) == {'label_noise': .4}


def test_feature_mixture_keeps_target_under_real_injection():
    frame = pd.DataFrame({'group': ['a']*20+['b']*20, 'feature': ['word']*20+['value']*20,
                          'target': ['yes','no']*20})
    split = Split(frame, frame.target.to_numpy(), frame[['group','feature']], frame.target.to_numpy(), frame)
    dirty, mask = inject_training(split, error_spec('feature_mixture', .4), 7,
                                  [('group','feature')], 'target')
    assert dirty.target.equals(frame.target)
    assert not mask[:,-1].any()
    assert mask[:,:-1].any()
