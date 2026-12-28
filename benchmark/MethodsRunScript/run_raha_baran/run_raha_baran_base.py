"""Run the Raha and Baran baseline on the selected datasets and seeds."""
from __future__ import annotations

from benchmark.tools.baseline_io import run_cli

METHOD = "raha_baran"
WRAPPER = "benchmark.Methods.RahaBaran.raha_baran_wrapper"


def main() -> int:
    """Run the raha_baran baseline over the requested dataset and seed grid."""
    return run_cli(METHOD, WRAPPER)


if __name__ == "__main__":
    raise SystemExit(main())
