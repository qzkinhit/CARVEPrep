"""Run the RHO-LOSS baseline on the selected datasets and seeds."""
from __future__ import annotations

from benchmark.tools.baseline_io import run_cli

METHOD = "rho_loss"
WRAPPER = "benchmark.Methods.selection.rho_loss_wrapper"


def main() -> int:
    """Run the rho_loss baseline over the requested dataset and seed grid."""
    return run_cli(METHOD, WRAPPER)


if __name__ == "__main__":
    raise SystemExit(main())
