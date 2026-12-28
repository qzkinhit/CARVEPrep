#!/bin/bash
# Run the DownweightAll baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/downweightall benchmark/logs

echo "[downweightall] repository root: $REPO_ROOT"
echo "[downweightall] interpreter:     $PYTHON"
echo "[downweightall] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_downweightall/run_downweightall_base.py "$@"

echo "[downweightall] finished:        $(date)"
echo "[downweightall] results:         benchmark/results/downweightall/"
