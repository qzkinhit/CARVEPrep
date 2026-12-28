"""Test paired bootstrap adoption, certified adoption and candidate selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import AdoptionRule, CARVEPrepConfig
from carveprep.core.adoption.adopt import adopt_policy, topk_candidates
from carveprep.core.adoption.bootstrap_rule import bootstrap_adopt, paired_bootstrap_gain
from carveprep.core.adoption.certified_rule import betting_evalue, certified_adopt


def test_paired_bootstrap_separates_a_winner_from_a_loser():
    rng = np.random.default_rng(0)
    base = rng.random(400)
    winner = np.clip(base + 0.10, 0, 1)
    loser = np.clip(base - 0.10, 0, 1)
    gain_w, beat_w = paired_bootstrap_gain(winner, base, n_boot=200, seed=1)
    gain_l, beat_l = paired_bootstrap_gain(loser, base, n_boot=200, seed=1)
    assert gain_w > 0 and beat_w > 0.9
    assert gain_l < 0 and beat_l < 0.1
    cfg = CARVEPrepConfig()
    assert bootstrap_adopt(gain_w, beat_w, cfg.switch_margin, 0.0, cfg.bootstrap_p_beat)
    assert not bootstrap_adopt(gain_l, beat_l, cfg.switch_margin, 0.0, cfg.bootstrap_p_beat)


def test_a_candidate_indistinguishable_from_the_anchor_is_not_adopted():
    rng = np.random.default_rng(3)
    base = rng.random(300)
    same = base + rng.normal(0, 1e-3, size=base.size)
    cfg = CARVEPrepConfig()
    gain, p_beat = paired_bootstrap_gain(same, base, n_boot=200, seed=1)
    assert not bootstrap_adopt(gain, p_beat, cfg.switch_margin, 0.0, cfg.bootstrap_p_beat)


def test_evalue_grows_with_the_mean_difference():
    rng = np.random.default_rng(2)
    values = [betting_evalue(rng.normal(delta, 0.2, size=400), eps=0.02, seed=0)
              for delta in (0.0, 0.05, 0.15)]
    assert values[0] < values[1] < values[2]


def test_certified_rule_is_more_conservative_than_the_bootstrap_rule():
    rng = np.random.default_rng(5)
    base = rng.random(220)
    candidate = np.clip(base + 0.02, 0, 1)
    cfg = CARVEPrepConfig(adoption_rule=AdoptionRule.CERTIFIED)
    diff = candidate - base
    certified = certified_adopt(diff, 8, cfg.adopt_eps, cfg.adopt_delta, cfg.switch_margin, 0.0)
    gain, p_beat = paired_bootstrap_gain(candidate, base, n_boot=200, seed=1)
    bootstrap = bootstrap_adopt(gain, p_beat, cfg.switch_margin, 0.0, cfg.bootstrap_p_beat)
    assert bootstrap
    assert not certified


def test_topk_keeps_the_anchor_and_the_best_scoring_candidates():
    scores = {"nofix": 0.5, "a": 0.7, "b": 0.6, "c": None, "d": 0.9}
    shortlist = topk_candidates(scores, 2)
    assert shortlist[0] == "nofix"
    assert shortlist[1:] == ["d", "a"]
    assert "c" not in shortlist


def test_adoption_without_a_label_returns_the_largest_budget():
    from carveprep.tests.conftest import make_fd_table
    frame = make_fd_table()
    candidates = {"nofix": (frame, None), "carveprep@1.0": (frame, np.ones(len(frame)))}

    class Meta:
        label_column = None
        task_type = "classification"
        feature_columns = list(frame.columns)

    chosen, scores = adopt_policy(candidates, None, Meta(), CARVEPrepConfig())
    assert chosen == "carveprep@1.0"
    assert scores == {}


def _influence_spectrum(fraction: float = 0.3):
    """Build the anchor spectrum on the synthetic FD table with a clean reference frame."""
    from carveprep.config import EvidenceTier
    from carveprep.core.adoption.candidate_policies import build_candidates
    from carveprep.tests.conftest import corrupt_fd_table, make_evidence, make_fd_table

    clean = make_fd_table(n_groups=12, per_group=6, seed=0)
    dirty, fd_mask, _typo_mask = corrupt_fd_table(clean, rate=0.15, seed=1)
    reference = make_fd_table(n_groups=12, per_group=4, seed=5)
    tier = np.where(fd_mask, float(EvidenceTier.DIRECTED_WITNESS), 0.0)
    candidate = np.full(dirty.shape, None, dtype=object)
    rows, cols = np.where(fd_mask)
    candidate[rows, cols] = clean.to_numpy(dtype=object)[rows, cols]
    evidence = make_evidence(tier, candidate=candidate, gate=fd_mask)

    class Meta:
        label_column = "label"
        task_type = "classification"
        feature_columns = ["key", "b_code", "c_code", "reading"]
        is_timeseries = False

    cfg = CARVEPrepConfig(cleaning_fractions=(fraction,), bootstrap_n=50, device="cpu", seed=0)
    score = np.linspace(1.0, 0.0, len(dirty))
    fds = [("key", "b_code"), ("key", "c_code")]
    candidates = build_candidates(dirty, fds, Meta(), cfg, reference, evidence, score)
    return candidates, dirty, fd_mask, reference, Meta(), cfg


def test_influence_candidates_delete_the_budgeted_number_of_records():
    fraction = 0.3
    candidates, dirty, _mask, _reference, _meta, _cfg = _influence_spectrum(fraction)
    expected = int(np.ceil(fraction * len(dirty)))
    for name in (f"influence@{fraction}", f"influence_repair@{fraction}",
                 f"rho_loss@{fraction}", f"rho_loss_repair@{fraction}"):
        assert name in candidates
        weights = np.asarray(candidates[name][1], dtype=float)
        assert int((weights <= 0.0).sum()) == expected
        assert set(np.unique(weights)) <= {0.0, 1.0}


def test_influence_repair_writes_only_gate_passed_cells_of_retained_records():
    fraction = 0.3
    candidates, dirty, mask, _reference, _meta, _cfg = _influence_spectrum(fraction)
    deletion_table, weights = candidates[f"influence@{fraction}"]
    repair_table, repair_weights = candidates[f"influence_repair@{fraction}"]
    assert np.array_equal(np.asarray(weights, dtype=float),
                          np.asarray(repair_weights, dtype=float))
    changed = deletion_table.astype(str).to_numpy() != repair_table.astype(str).to_numpy()
    retained = np.asarray(weights, dtype=float) > 0.0
    assert changed.any()
    assert not changed[~retained].any()
    assert np.array_equal(changed, mask & retained[:, None])


def test_influence_candidates_are_absent_without_a_reference_frame():
    from carveprep.core.adoption.candidate_policies import build_candidates
    from carveprep.tests.conftest import corrupt_fd_table, make_evidence, make_fd_table

    clean = make_fd_table(n_groups=12, per_group=6, seed=0)
    dirty, fd_mask, _typo = corrupt_fd_table(clean, rate=0.15, seed=1)
    evidence = make_evidence(np.zeros(dirty.shape), gate=fd_mask)

    class Meta:
        label_column = "label"
        task_type = "classification"
        feature_columns = ["key", "b_code", "c_code", "reading"]
        is_timeseries = False

    cfg = CARVEPrepConfig(cleaning_fractions=(0.3,), device="cpu", seed=0)
    candidates = build_candidates(dirty, [("key", "b_code")], Meta(), cfg, None, evidence,
                                  np.linspace(1.0, 0.0, len(dirty)))
    assert not [name for name in candidates if name.startswith(("influence", "rho_loss"))]


def test_shortlist_keeps_the_influence_candidates_the_probe_underrates():
    scores = {"nofix": 0.5, "a": 0.9, "b": 0.8, "influence@0.3": 0.1, "influence_repair@0.3": None,
              "rho_loss@0.3": 0.0}
    shortlist = topk_candidates(scores, 1)
    assert shortlist[0] == "nofix"
    assert "a" in shortlist
    assert "influence@0.3" in shortlist and "influence_repair@0.3" in shortlist
    assert "rho_loss@0.3" in shortlist
    assert shortlist.count("influence@0.3") == 1


SMOOTHING_CANDIDATES = ("fillinterp", "rollmed5", "ewma0.3")


def _sequential_spectrum(ts_candidates: bool) -> dict:
    """The anchors spectrum on a synthetic sequential classification blob, flag on or off."""
    from carveprep.core.adoption.candidate_policies import build_candidates
    from carveprep.tests.conftest import make_evidence

    rng = np.random.default_rng(0)
    n = 60
    dirty = pd.DataFrame({"ch0": np.round(rng.normal(size=n), 3),
                          "ch1": np.round(rng.normal(size=n), 3),
                          "label": np.where(np.arange(n) < n // 2, "normal", "anomaly")})

    class Meta:
        label_column = "label"
        task_type = "classification"
        feature_columns = ["ch0", "ch1"]
        is_timeseries = True

    cfg = CARVEPrepConfig(cleaning_fractions=(0.3,), device="cpu", seed=0,
                     ts_candidates=ts_candidates)
    evidence = make_evidence(np.zeros(dirty.shape))
    return build_candidates(dirty, [], Meta(), cfg, None, evidence, np.linspace(1.0, 0.0, n))


def test_ts_candidates_flag_adds_the_smoothing_candidates_to_the_anchor_spectrum():
    candidates = _sequential_spectrum(True)
    for name in SMOOTHING_CANDIDATES:
        assert name in candidates
        assert candidates[name][1] is None


def test_the_anchor_spectrum_has_no_smoothing_candidates_by_default():
    candidates = _sequential_spectrum(False)
    assert not [name for name in candidates if name in SMOOTHING_CANDIDATES]
    assert CARVEPrepConfig().ts_candidates is False


def _race_setup():
    """Set per-record scores for three candidates and the baseline."""
    from carveprep.core.adoption.adopt import race_adopt

    class Meta:
        label_column = "label"
        task_type = "classification"
        feature_columns = ["feature"]
        is_timeseries = False

    n = 400
    quality = {"nofix": 0.60, "weak": 0.45, "good": 0.72, "close": 0.70}
    calls: list[tuple[str, int]] = []

    def run_scorer(table, weights, reference_frame, label, task, features, run_index):
        name = str(table["tag"].iloc[0])
        calls.append((name, run_index))
        rng = np.random.default_rng(hash((name, run_index)) % (2**32))
        return (rng.random(n) < quality[name]).astype(float)

    candidates = {name: (pd.DataFrame({"tag": [name] * 4, "label": ["a", "b"] * 2}), None) for name in quality}
    reference = pd.DataFrame({"feature": np.arange(n), "label": ["a", "b"] * (n // 2)})
    from carveprep.config import CARVEPrepConfig
    cfg = CARVEPrepConfig(device="cpu", probe_seeds=3, bootstrap_n=100, seed=0)
    return race_adopt, candidates, reference, Meta(), cfg, run_scorer, calls


def test_the_race_eliminates_a_clear_loser_early_and_keeps_the_budget():
    race_adopt, candidates, reference, meta, cfg, run_scorer, calls = _race_setup()
    cfg = cfg.with_updates(adoption_min_runs=1)
    chosen, scores = race_adopt(candidates, reference, meta, cfg, run_scorer)
    runs = {name: sum(1 for c, _ in calls if c == name) for name in candidates}
    assert runs["weak"] == 1
    assert sum(runs.values()) <= cfg.probe_seeds * len(candidates)
    assert runs["good"] >= runs["weak"] and runs["close"] >= runs["weak"]
    assert chosen == "good"
    assert scores["good|runs"] == runs["good"] and scores["weak"] is not None


def test_the_race_adopts_nothing_without_evidence_over_the_anchor():
    race_adopt, candidates, reference, meta, cfg, run_scorer, calls = _race_setup()
    tied = {name: candidates[name] for name in ("nofix", "close")}

    def flat_scorer(table, weights, reference_frame, label, task, features, run_index):
        rng = np.random.default_rng(run_index)
        return (rng.random(len(reference_frame)) < 0.6).astype(float)

    chosen, scores = race_adopt(tied, reference, meta, cfg, flat_scorer)
    assert chosen == "nofix"


def test_an_unscorable_anchor_adopts_nothing():
    race_adopt, candidates, reference, meta, cfg, run_scorer, calls = _race_setup()

    def scorer(table, weights, reference_frame, label, task, features, run_index):
        return None if str(table["tag"].iloc[0]) == "nofix" else run_scorer(table, weights, reference_frame, label, task, features, run_index)

    chosen, scores = race_adopt(candidates, reference, meta, cfg, scorer)
    assert chosen == "nofix"


def test_gp_ucb_finds_the_high_region_of_a_smooth_objective():
    from carveprep.core.adoption.bo_search import gp_ucb_search, top_knobs
    bounds = np.array([[0.05, 0.3], [0.25, 1.5], [0.1, 0.6]])
    target = np.array([0.2, 0.9, 0.3])

    def objective(knobs):
        z = (np.array(knobs) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        t = (target - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        return 1.0 - float(np.sum((z - t) ** 2))

    results = gp_ucb_search(objective, bounds, n_init=6, n_total=20, beta=2.0, seed=0)
    assert len(results) == 20
    best = top_knobs(results, 2)
    assert len(best) == 2 and best[0].score >= best[1].score
    assert best[0].score > 0.9, best[0]
    assert np.max(np.abs(np.array(best[0].knobs) - np.array(best[1].knobs))) >= 0.05


def test_an_unscorable_point_records_the_floor_and_the_search_continues():
    from carveprep.core.adoption.bo_search import gp_ucb_search
    bounds = np.array([[0.05, 0.3], [0.25, 1.5], [0.1, 0.6]])
    results = gp_ucb_search(lambda knobs: None if knobs[0] > 0.2 else knobs[0], bounds, 4, 8, 2.0, 1)
    assert len(results) == 8 and all(np.isfinite(r.score) for r in results)


def test_the_facade_adds_bo_candidates_under_the_proxy_probe():
    from carveprep.api.carveprep import CARVEPrep
    from carveprep.config import CARVEPrepConfig
    from carveprep.tests.conftest import corrupt_fd_table, make_fd_table
    from carveprep.utils.contracts import DatasetBlob

    clean = make_fd_table(n_groups=20, per_group=6, seed=0)
    dirty, _mask, _typo = corrupt_fd_table(clean, rate=0.15, seed=1)
    reference = make_fd_table(n_groups=10, per_group=4, seed=3)
    blob = DatasetBlob(name="fake", dirty=dirty, clean=None, fds=[("key", "b_code")], label_column="label",
                       task_type="classification", feature_columns=["key", "b_code", "c_code", "reading"])
    cfg = CARVEPrepConfig(device="cpu", cleaning_fractions=(0.3,), bo_candidates=True, bo_evaluations=6,
                          bo_top=2, adoption_probe="proxy", adoption_racing=False, bootstrap_n=30,
                          value_episodes=2, seed=0)
    result = CARVEPrep(cfg=cfg, adapter=None).allocate(blob, reference_frame=reference)
    names = [name for name in result.candidate_scores if name.startswith("bo")]
    assert len(names) == 2, result.candidate_scores
    assert all(name.count("/") == 2 for name in names)


def test_the_win_rate_is_corrected_for_the_number_of_candidates():
    from carveprep.core.adoption.bootstrap_rule import corrected_p_beat
    assert corrected_p_beat(0.9, 1) == pytest.approx(0.9)
    assert corrected_p_beat(0.9, 5) == pytest.approx(0.98)
    assert corrected_p_beat(0.9, 10) == pytest.approx(0.99)
    assert corrected_p_beat(0.9, 0) == pytest.approx(0.9), "an empty spectrum leaves the threshold alone"


def test_the_race_gives_every_finalist_the_minimum_runs_before_eliminating_it():
    race_adopt, candidates, reference, meta, cfg, run_scorer, calls = _race_setup()
    cfg = cfg.with_updates(adoption_min_runs=2)
    chosen, scores = race_adopt(candidates, reference, meta, cfg, run_scorer)
    runs = {name: sum(1 for c, _ in calls if c == name) for name in candidates}
    assert min(runs.values()) >= 2, runs
    assert sum(runs.values()) <= cfg.probe_seeds * len(candidates)


def test_model_proposals_recover_a_group_value_and_enter_the_spectrum():
    from carveprep.api.carveprep import CARVEPrep
    from carveprep.config import CARVEPrepConfig
    from carveprep.core.signals.prior_score import cell_predictions
    from carveprep.config import PriorBackend
    from carveprep.tests.conftest import corrupt_fd_table, make_fd_table
    from carveprep.utils.contracts import DatasetBlob

    clean = make_fd_table(n_groups=24, per_group=8, seed=0)
    dirty, mask, _typo = corrupt_fd_table(clean, rate=0.15, seed=1)
    j = list(dirty.columns).index("b_code")
    predicted, confidence = cell_predictions(dirty, PriorBackend.LIGHTGBM, 4, 10000, 0, None, [j])
    corrupted = np.flatnonzero(mask[:, j])
    hits = np.mean([predicted[i, j] == str(clean.iloc[i, j]) for i in corrupted])
    assert hits >= 0.8, hits
    assert confidence[corrupted, j].mean() > 0.5
    reference = make_fd_table(n_groups=40, per_group=8, seed=3)
    # Omit the dependency to isolate repairs proposed by the column model.
    blob = DatasetBlob(name="fake", dirty=dirty, clean=None, fds=[], label_column="label",
                       task_type="classification", feature_columns=["key", "b_code", "c_code", "reading"])
    cfg = CARVEPrepConfig(device="cpu", cleaning_fractions=(0.3,), model_repair=True, cell_prior=True,
                          adoption_probe="proxy", adoption_racing=False, bootstrap_n=30, value_episodes=2,
                          seed=0, prior_backend=PriorBackend.LIGHTGBM)
    result = CARVEPrep(cfg=cfg, adapter=None).allocate(blob, reference_frame=reference)
    threshold = result.evidence.model_threshold
    assert threshold is not None
    present = any(name.startswith("carveprep_model@") for name in result.candidate_scores)
    assert present == bool(np.isfinite(threshold)), (threshold, result.candidate_scores)
