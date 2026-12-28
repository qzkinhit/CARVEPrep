"""Run the DoNothing baseline on the selected datasets and seeds."""
from __future__ import annotations

from benchmark.tools.baseline_io import run_cli

METHOD = "donothing"
WRAPPER = "benchmark.Methods.DoNothing.donothing_wrapper"


def main() -> int:
    """Run the donothing baseline over the requested dataset and seed grid."""
    return run_cli(METHOD, WRAPPER)


if __name__ == "__main__":
    raise SystemExit(main())
