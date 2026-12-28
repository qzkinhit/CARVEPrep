#!/bin/bash
# Run the DoNothing baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/donothing benchmark/logs

echo "[donothing] repository root: $REPO_ROOT"
echo "[donothing] interpreter:     $PYTHON"
echo "[donothing] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_donothing/run_donothing_base.py "$@"

echo "[donothing] finished:        $(date)"
echo "[donothing] results:         benchmark/results/donothing/"
