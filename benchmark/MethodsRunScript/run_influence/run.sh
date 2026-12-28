#!/bin/bash
# Run the reference likelihood baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/influence benchmark/logs

echo "[influence] repository root: $REPO_ROOT"
echo "[influence] interpreter:     $PYTHON"
echo "[influence] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_influence/run_influence_base.py "$@"

echo "[influence] finished:        $(date)"
echo "[influence] results:         benchmark/results/influence/"
