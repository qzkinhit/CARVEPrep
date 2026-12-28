"""Test baseline wrappers on synthetic records with known errors."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from benchmark.Methods.ActiveClean import activeclean_wrapper
from benchmark.Methods.Cleanlab import cleanlab_wrapper
from benchmark.Methods.PriorAlign import prior_align_wrapper
from benchmark.Methods.PriorAlign.prioralign import OPERATORS
from carveprep.config import CARVEPrepConfig, PriorBackend
from carveprep.utils.contracts import DatasetBlob
from posttrain.tabpfn_lane.baselines import DEFAULT_BASELINES, OFF_BY_DEFAULT, load_baseline, run_baseline
from posttrain.tabpfn_lane.common import Split, StrategyContext

POOL_ROWS = 200
REFERENCE_ROWS = 200
BUDGET_FRACTION = 0.15
N_FLIPPED = 24
N_SUFFIXED = 80
N_DUPLICATE = 20
SUFFIX = "kg"
FEATURES = ["grp", "tag", "reading"]
LABEL = "label"
NO_FDS: list[tuple[str, str]] = []
WIRED = ("cleanlab", "activeclean", "prior_align", "picket", "dsir", "el2n", "rho_loss", "influence",
         "dataoob", "forgetting", "herding", "grand")


def make_clean_frame(n: int, seed: int) -> pd.DataFrame:
    """Clean records whose label is a function of the ``grp`` column alone."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 10, size=n)
    return pd.DataFrame({
        "grp": [f"g{k}" for k in group],
        "tag": [f"t{k}" for k in rng.integers(0, 5, size=n)],
        "reading": np.round(rng.normal(loc=10.0, scale=1.0, size=n), 3).astype(object),
        LABEL: np.where(group < 5, "pos", "neg"),
    })


def make_pool(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Create duplicate records, flipped labels and numeric readings with suffixes."""
    rng = np.random.default_rng(seed + 100)
    distinct = make_clean_frame(POOL_ROWS - N_DUPLICATE, seed)
    copies = distinct.iloc[rng.choice(len(distinct), size=N_DUPLICATE, replace=False)]
    dirty = pd.concat([distinct, copies], ignore_index=True)
    flipped = rng.choice(POOL_ROWS, size=N_FLIPPED, replace=False)
    dirty.loc[flipped, LABEL] = np.where(dirty.loc[flipped, LABEL] == "pos", "neg", "pos")
    suffixed = rng.choice(POOL_ROWS, size=N_SUFFIXED, replace=False)
    dirty.loc[suffixed, "reading"] = [f"{v}{SUFFIX}" for v in dirty.loc[suffixed, "reading"]]
    return dirty, np.sort(flipped), np.sort(suffixed)


def make_blob(dirty: pd.DataFrame) -> DatasetBlob:
    """A minimal blob carrying the four fields the shared contract reads."""
    return DatasetBlob(name="extra", dirty=dirty, clean=None, fds=NO_FDS, label_column=LABEL,
                       task_type="classification", feature_columns=FEATURES)


def budget_of(n: int = POOL_ROWS) -> int:
    """Return the record budget shared by all methods."""
    return int(math.ceil(BUDGET_FRACTION * n))


def run(wrapper, dirty: pd.DataFrame, reference: pd.DataFrame, seed: int = 0) -> dict:
    """Call a baseline wrapper with the driver arguments."""
    return wrapper.clean(dirty, NO_FDS, make_blob(dirty), reference,
                         budget_fraction=BUDGET_FRACTION, seed=seed)


def make_context(seed: int = 0) -> StrategyContext:
    """Build a baseline context from the synthetic table and reference records."""
    dirty, _flipped, _suffixed = make_pool(seed)
    reference = make_clean_frame(REFERENCE_ROWS, seed=7)
    split = Split(train_df=dirty, y_train=dirty[LABEL].astype(str).to_numpy(),
                  test_X=reference[FEATURES], test_y=reference[LABEL].astype(str).to_numpy(),
                  reference_df=reference)
    cfg = CARVEPrepConfig(prior_backend=PriorBackend.LOGREG, device="cpu", seed=seed,
                     cleaning_fractions=(BUDGET_FRACTION,))
    return StrategyContext(blob=make_blob(dirty), split=split, dirty=dirty,
                           truth=np.zeros(dirty.shape, dtype=bool), cfg=cfg, adapter=None,
                           cleaning_fraction=BUDGET_FRACTION)


def test_every_wired_baseline_imports() -> None:
    assert set(DEFAULT_BASELINES) == set(WIRED), (
        f"default list {DEFAULT_BASELINES} does not match the wired set {WIRED}")
    for name in DEFAULT_BASELINES:
        assert callable(load_baseline(name)), f"{name} did not resolve to a callable"


def test_the_isolated_baseline_stays_out_of_the_default_list() -> None:
    for name in OFF_BY_DEFAULT:
        assert name not in DEFAULT_BASELINES, f"{name} is not runnable and must not be a default"


def test_every_wired_baseline_runs_through_the_driver_path() -> None:
    for name in DEFAULT_BASELINES:
        ctx = make_context()
        frame, y, weight = run_baseline(name, ctx)
        assert len(frame) == POOL_ROWS and len(y) == POOL_ROWS and len(weight) == POOL_ROWS, (
            f"{name} returned {len(frame)} records, {len(y)} labels and {len(weight)} weights")
        assert np.all(np.isfinite(weight)) and np.all(weight >= 0), f"{name} returned an illegal weight"
        assert ctx.info["chosen_policy"] == name


def test_cleanlab_prunes_exactly_the_budget() -> None:
    dirty, _flipped, _suffixed = make_pool()
    result = run(cleanlab_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    weight = np.asarray(result["sample_weight"], dtype=float)
    assert weight.shape == (POOL_ROWS,)
    assert int((weight <= 0).sum()) == budget_of(), (
        f"pruned {int((weight <= 0).sum())} records at a budget of {budget_of()}")
    assert np.all(weight[weight > 0] == 1.0), "a surviving record carries a weight other than 1"


def test_cleanlab_writes_no_cell_and_flags_only_the_label() -> None:
    dirty, _flipped, _suffixed = make_pool()
    result = run(cleanlab_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    assert result["repaired"].astype(str).equals(dirty.astype(str))
    flagged = np.asarray(result["flagged"], dtype=bool)
    label_column = list(dirty.columns).index(LABEL)
    assert flagged[:, label_column].sum() == flagged.sum(), "a cell outside the label column is flagged"
    pruned = np.asarray(result["sample_weight"], dtype=float) <= 0
    assert np.array_equal(flagged[:, label_column], pruned), "the flagged set is not the pruned set"


def test_cleanlab_finds_the_flipped_labels_far_above_the_random_flagger() -> None:
    dirty, flipped, _suffixed = make_pool()
    result = run(cleanlab_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    pruned = np.flatnonzero(np.asarray(result["sample_weight"], dtype=float) <= 0)
    hits = len(set(pruned.tolist()) & set(flipped.tolist()))
    precision = hits / len(pruned)
    random_flagger = N_FLIPPED / POOL_ROWS
    assert precision >= 4 * random_flagger, (
        f"precision {precision:.3f} against a random flagger's {random_flagger:.3f}")
    assert hits / N_FLIPPED >= 0.7, f"recall {hits / N_FLIPPED:.3f} of {N_FLIPPED} flipped labels"


def test_cleanlab_closed_form_matches_the_budget_without_the_package(monkeypatch) -> None:
    from benchmark.Methods.Cleanlab import cleanlab as cleanlab_module

    monkeypatch.setattr(cleanlab_module, "HAS_CLEANLAB", False)
    dirty, flipped, _suffixed = make_pool()
    result = run(cleanlab_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    weight = np.asarray(result["sample_weight"], dtype=float)
    assert result["ranking_source"] == "closed-form self-confidence ranking"
    assert int((weight <= 0).sum()) == budget_of()
    assert np.all(weight[weight > 0] == 1.0)
    pruned = np.flatnonzero(weight <= 0)
    hits = len(set(pruned.tolist()) & set(flipped.tolist()))
    assert hits / len(pruned) >= 4 * (N_FLIPPED / POOL_ROWS)


def test_activeclean_spends_exactly_the_budget_on_the_oracle() -> None:
    dirty, _flipped, _suffixed = make_pool()
    result = run(activeclean_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    assert result["n_oracle_records"] == budget_of(), (
        f"{result['n_oracle_records']} oracle calls at a budget of {budget_of()}")
    assert result["labeling_budget"] == budget_of()


def test_activeclean_returns_positive_weights_and_writes_no_cell() -> None:
    dirty, _flipped, _suffixed = make_pool()
    result = run(activeclean_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    weight = np.asarray(result["sample_weight"], dtype=float)
    assert weight.shape == (POOL_ROWS,)
    assert np.all(np.isfinite(weight)) and np.all(weight > 0), "an importance weight is not positive"
    assert int((weight != 1.0).sum()) <= budget_of(), "more records were reweighted than sampled"
    assert result["repaired"].astype(str).equals(dirty.astype(str))
    assert not np.asarray(result["flagged"], dtype=bool).any()


def test_activeclean_reweights_a_different_set_at_a_different_seed() -> None:
    dirty, _flipped, _suffixed = make_pool()
    reference = make_clean_frame(REFERENCE_ROWS, seed=7)
    first = np.asarray(run(activeclean_wrapper, dirty, reference, seed=0)["sample_weight"])
    second = np.asarray(run(activeclean_wrapper, dirty, reference, seed=1)["sample_weight"])
    assert set(np.flatnonzero(first != 1.0).tolist()) != set(np.flatnonzero(second != 1.0).tolist())


def test_prior_align_returns_binary_weights_and_a_legal_sequence() -> None:
    dirty, _flipped, _suffixed = make_pool()
    result = run(prior_align_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    weight = np.asarray(result["sample_weight"], dtype=float)
    assert weight.shape == (POOL_ROWS,)
    assert set(np.unique(weight)).issubset({0.0, 1.0}), f"weights are not binary: {np.unique(weight)}"
    assert set(result["chosen_sequence"]).issubset(set(OPERATORS) | {"none"})
    later_copy = result["repaired"][FEATURES].astype(str).duplicated(keep="first").to_numpy()
    deleted = set(np.flatnonzero(weight <= 0).tolist())
    assert deleted.issubset(set(np.flatnonzero(later_copy).tolist())), (
        "a record that is the first copy of its feature vector was deleted")
    assert len(deleted) == N_DUPLICATE, (
        f"{len(deleted)} records deleted for a duplicate block of {N_DUPLICATE}")


def test_prior_align_canonicalizes_exactly_the_suffixed_cells() -> None:
    dirty, _flipped, suffixed = make_pool()
    result = run(prior_align_wrapper, dirty, make_clean_frame(REFERENCE_ROWS, seed=7))
    assert "canonicalize" in result["chosen_sequence"], (
        f"the greedy sequence {result['chosen_sequence']} skipped the operator the pool needs")
    changed = result["repaired"].astype(str).to_numpy() != dirty.astype(str).to_numpy()
    columns = list(dirty.columns)
    assert not changed[:, [columns.index(c) for c in ("grp", "tag", LABEL)]].any(), (
        "an operator wrote outside the numeric column it is defined on")
    assert set(np.flatnonzero(changed[:, columns.index("reading")]).tolist()) == set(suffixed.tolist()), (
        "the rewritten cells are not exactly the suffixed ones")
