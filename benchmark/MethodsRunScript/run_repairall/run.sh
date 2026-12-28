#!/bin/bash
# Run the RepairAll baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/repairall benchmark/logs

echo "[repairall] repository root: $REPO_ROOT"
echo "[repairall] interpreter:     $PYTHON"
echo "[repairall] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_repairall/run_repairall_base.py "$@"

echo "[repairall] finished:        $(date)"
echo "[repairall] results:         benchmark/results/repairall/"
