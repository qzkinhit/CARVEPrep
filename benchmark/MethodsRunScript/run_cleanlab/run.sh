#!/bin/bash
# Run the Cleanlab baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/cleanlab benchmark/logs

echo "[cleanlab] repository root: $REPO_ROOT"
echo "[cleanlab] interpreter:     $PYTHON"
echo "[cleanlab] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_cleanlab/run_cleanlab_base.py "$@"

echo "[cleanlab] finished:        $(date)"
echo "[cleanlab] results:         benchmark/results/cleanlab/"
