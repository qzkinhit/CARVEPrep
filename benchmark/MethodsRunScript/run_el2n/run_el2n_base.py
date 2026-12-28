"""Run the EL2N baseline on the selected datasets and seeds."""
from __future__ import annotations

from benchmark.tools.baseline_io import run_cli

METHOD = "el2n"
WRAPPER = "benchmark.Methods.selection.el2n_wrapper"


def main() -> int:
    """Run the el2n baseline over the requested dataset and seed grid."""
    return run_cli(METHOD, WRAPPER)


if __name__ == "__main__":
    raise SystemExit(main())
