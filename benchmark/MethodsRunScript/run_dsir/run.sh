#!/bin/bash
# Run the DSIR baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/dsir benchmark/logs

echo "[dsir] repository root: $REPO_ROOT"
echo "[dsir] interpreter:     $PYTHON"
echo "[dsir] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_dsir/run_dsir_base.py "$@"

echo "[dsir] finished:        $(date)"
echo "[dsir] results:         benchmark/results/dsir/"
