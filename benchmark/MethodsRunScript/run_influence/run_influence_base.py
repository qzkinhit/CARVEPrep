"""Run the reference likelihood baseline on the selected datasets and seeds."""
from __future__ import annotations

from benchmark.tools.baseline_io import run_cli

METHOD = "influence"
WRAPPER = "benchmark.Methods.selection.influence_wrapper"


def main() -> int:
    """Run the influence baseline over the requested dataset and seed grid."""
    return run_cli(METHOD, WRAPPER)


if __name__ == "__main__":
    raise SystemExit(main())
