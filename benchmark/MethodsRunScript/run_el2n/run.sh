#!/bin/bash
# Run the EL2N baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/el2n benchmark/logs

echo "[el2n] repository root: $REPO_ROOT"
echo "[el2n] interpreter:     $PYTHON"
echo "[el2n] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_el2n/run_el2n_base.py "$@"

echo "[el2n] finished:        $(date)"
echo "[el2n] results:         benchmark/results/el2n/"
