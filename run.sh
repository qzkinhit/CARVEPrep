#!/bin/bash
# Pass setup, smoke or local to the CARVEPrep runner.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/run_carveprep/run.sh" "$@"
