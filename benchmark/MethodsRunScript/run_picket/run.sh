#!/bin/bash
# Run the Picket baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/picket benchmark/logs

echo "[picket] repository root: $REPO_ROOT"
echo "[picket] interpreter:     $PYTHON"
echo "[picket] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_picket/run_picket_base.py "$@"

echo "[picket] finished:        $(date)"
echo "[picket] results:         benchmark/results/picket/"
