#!/bin/bash
# Run the PriorAlign baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/prior_align benchmark/logs

echo "[prior_align] repository root: $REPO_ROOT"
echo "[prior_align] interpreter:     $PYTHON"
echo "[prior_align] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_prior_align/run_prior_align_base.py "$@"

echo "[prior_align] finished:        $(date)"
echo "[prior_align] results:         benchmark/results/prior_align/"
