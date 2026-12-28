"""Run the ActiveClean baseline on the selected datasets and seeds."""
from __future__ import annotations

from benchmark.tools.baseline_io import run_cli

METHOD = "activeclean"
WRAPPER = "benchmark.Methods.ActiveClean.activeclean_wrapper"


def main() -> int:
    """Run the activeclean baseline over the requested dataset and seed grid."""
    return run_cli(METHOD, WRAPPER)


if __name__ == "__main__":
    raise SystemExit(main())
