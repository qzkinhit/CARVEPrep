"""Map baseline names to cleaning functions for the tabular experiments."""
from __future__ import annotations

import importlib
from typing import Callable

import numpy as np

from posttrain.tabpfn_lane.common import Prepared, StrategyContext

BASELINE_MODULES: dict[str, str] = {
    "cleanlab": "benchmark.Methods.Cleanlab.cleanlab_wrapper",
    "raha_baran": "benchmark.Methods.RahaBaran.raha_baran_wrapper",
    "boostclean": "benchmark.Methods.BoostClean.boostclean_wrapper",
    "activeclean": "benchmark.Methods.ActiveClean.activeclean_wrapper",
    "prior_align": "benchmark.Methods.PriorAlign.prior_align_wrapper",
    "picket": "benchmark.Methods.Picket.picket_wrapper",
    "dsir": "benchmark.Methods.selection.dsir_wrapper",
    "el2n": "benchmark.Methods.selection.el2n_wrapper",
    "rho_loss": "benchmark.Methods.selection.rho_loss_wrapper",
    "influence": "benchmark.Methods.selection.influence_wrapper",
    "dataoob": "benchmark.Methods.selection.dataoob_wrapper",
    "forgetting": "benchmark.Methods.selection.forgetting_wrapper",
    "herding": "benchmark.Methods.selection.herding_wrapper",
    "grand": "benchmark.Methods.selection.grand_wrapper",
    "jellyfish": "benchmark.Methods.Jellyfish.jellyfish_wrapper",
}
BASELINE_NAMES = tuple(BASELINE_MODULES)
# Select baselines that use an isolated environment or a language model explicitly.
OFF_BY_DEFAULT = ("raha_baran", "boostclean", "jellyfish")
DEFAULT_BASELINES = tuple(n for n in BASELINE_NAMES if n not in OFF_BY_DEFAULT)


def load_baseline(name: str) -> Callable[..., dict]:
    """Import the named baseline's ``clean`` function."""
    assert name in BASELINE_MODULES, f"unknown baseline {name!r}; choices {BASELINE_NAMES}"
    return importlib.import_module(BASELINE_MODULES[name]).clean


def run_baseline(name: str, ctx: StrategyContext) -> Prepared:
    """Run a baseline on the contaminated training table, passing the cleaning fraction to its wrapper."""
    from posttrain.tabpfn_lane.common import training_blob

    clean_fn = load_baseline(name)
    blob = training_blob(ctx)
    output = clean_fn(ctx.dirty, blob.fds, blob, ctx.split.reference_df,
                      budget_fraction=ctx.cleaning_fraction, seed=ctx.cfg.seed)
    repaired = output["repaired"].reset_index(drop=True)
    weight = output.get("sample_weight")
    weight = np.ones(len(repaired)) if weight is None else np.asarray(weight, dtype=float).reshape(-1)
    assert len(weight) == len(repaired), f"{name} returned {len(weight)} weights for {len(repaired)} records"
    ctx.info["chosen_policy"] = name
    return repaired, repaired[blob.label_column].astype(str).to_numpy(), weight
