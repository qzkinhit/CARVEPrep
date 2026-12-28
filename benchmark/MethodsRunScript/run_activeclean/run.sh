#!/bin/bash
# Run the ActiveClean baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/activeclean benchmark/logs

echo "[activeclean] repository root: $REPO_ROOT"
echo "[activeclean] interpreter:     $PYTHON"
echo "[activeclean] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_activeclean/run_activeclean_base.py "$@"

echo "[activeclean] finished:        $(date)"
echo "[activeclean] results:         benchmark/results/activeclean/"
