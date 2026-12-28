#!/bin/bash
# Run the RandomDelete baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/random_delete benchmark/logs

echo "[random_delete] repository root: $REPO_ROOT"
echo "[random_delete] interpreter:     $PYTHON"
echo "[random_delete] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_random_delete/run_random_delete_base.py "$@"

echo "[random_delete] finished:        $(date)"
echo "[random_delete] results:         benchmark/results/random_delete/"
