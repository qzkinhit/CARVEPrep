"""Check the placement of known errors under fixed policies."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from posttrain.tabpfn_lane.gt_placement import (FIELDS, build_parser, placement_masks, read_plan, repair_table,
                                                restore_frame, transform)

ENCODER = {"features": ["city", "amount"], "label": "label", "labels": ["p", "q"],
           "columns": {"city": {"kind": "categorical", "vocabulary": ["a", "b"], "unknown": -1},
                       "amount": {"kind": "numeric", "fill": 7.5}}}


def _frame_record(rows):
    return {"columns": ["city", "amount", "label"], "data": [["a", "1.5", "p"]] * rows}


def _write_plan(root, payload_edit=None):
    plan_dir, query_dir = root / "plan", root / "query"
    plan_dir.mkdir()
    query_dir.mkdir()
    payload = {"encoder": ENCODER}
    query = {"encoder": ENCODER, "checkpoint": _frame_record(168), "selection": _frame_record(180)}
    (plan_dir / "payload.json").write_text(json.dumps(payload))
    (query_dir / "ideal_payload.json").write_text(json.dumps(query))
    np.savez(plan_dir / "plans.npz", weights=np.ones((2, 3), dtype=np.float64))
    if payload_edit is not None:
        (plan_dir / "payload.json").write_text(payload_edit)
    return plan_dir, query_dir


def test_restore_frame_and_repair_table_write_gated_records_only():
    dirty = restore_frame({"columns": ["a", "b"], "data": [["x", "1"], ["y", "2"], ["z", "3"]]})
    candidates = [["X", None], ["Y", "20"], ["Z", "30"]]
    gate = np.array([[True, False], [True, True], [False, False]])
    repaired = repair_table(dirty, candidates, gate, np.array([True, False, True]))
    assert repaired.values.tolist() == [["X", "1"], ["y", "2"], ["z", "3"]]


def test_transform_uses_the_stored_encoder_only():
    frame = pd.DataFrame({"city": ["a", "b", "unseen"], "amount": ["1.5", "not a number", "2"], "label": ["p", "q", "p"]})
    features, labels = transform(frame, ENCODER)
    assert features["city"].tolist() == [0.0, 1.0, -1.0]
    assert features["amount"].tolist() == [1.5, 7.5, 2.0]
    assert labels.tolist() == [0, 1, 0]
    with pytest.raises(AssertionError):
        transform(frame.assign(label=["p", "q", "r"]), ENCODER)


def test_read_plan_accepts_matching_files_and_rejects_a_different_encoder(tmp_path):
    good = tmp_path / "good"
    good.mkdir()
    plan_dir, query_dir = _write_plan(good)
    payload, plan = read_plan(plan_dir, query_dir)
    assert len(payload["selection"]["data"]) == 180
    assert plan["weights"].shape == (2, 3)
    changed = tmp_path / "changed"
    changed.mkdir()
    plan_dir, query_dir = _write_plan(changed, payload_edit=json.dumps({"encoder": {}}))
    with pytest.raises(AssertionError):
        read_plan(plan_dir, query_dir)


def test_placement_masks_follow_the_seeded_draw():
    errors = np.zeros((6, 4), dtype=bool)
    errors[::2, 1:3] = True
    masks = placement_masks(errors, 3, count=4)
    assert len(masks) == 4
    for seed, mask in enumerate(masks):
        assert mask.sum() == 3 and not (mask & ~errors).any()
        chosen = np.random.default_rng(seed).choice(np.flatnonzero(errors.ravel()), 3, replace=False)
        assert set(np.flatnonzero(mask.ravel())) == set(chosen.tolist())


def test_parser_requires_every_input_directory():
    required = ["--group", "fixed", "--model_seed", "0", "--encoder", "c6", "--tag", "t", "--out", "o", "--artifacts_dir", "a"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(required)
    args = build_parser().parse_args(required + ["--plan_dir", "p", "--query_dir", "q", "--truth_dir", "r"])
    assert args.limit is None and args.device == "cuda" and str(args.plan_dir) == "p"
    assert "test_correct" in FIELDS
