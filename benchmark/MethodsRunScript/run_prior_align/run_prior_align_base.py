"""Run the PriorAlign baseline on the selected datasets and seeds."""
from __future__ import annotations

from benchmark.tools.baseline_io import run_cli

METHOD = "prior_align"
WRAPPER = "benchmark.Methods.PriorAlign.prior_align_wrapper"


def main() -> int:
    """Run the prior_align baseline over the requested dataset and seed grid."""
    return run_cli(METHOD, WRAPPER)


if __name__ == "__main__":
    raise SystemExit(main())
