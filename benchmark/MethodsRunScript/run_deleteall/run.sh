#!/bin/bash
# Run the DeleteAll baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/deleteall benchmark/logs

echo "[deleteall] repository root: $REPO_ROOT"
echo "[deleteall] interpreter:     $PYTHON"
echo "[deleteall] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_deleteall/run_deleteall_base.py "$@"

echo "[deleteall] finished:        $(date)"
echo "[deleteall] results:         benchmark/results/deleteall/"
