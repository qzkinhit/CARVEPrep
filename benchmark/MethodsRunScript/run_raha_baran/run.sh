#!/bin/bash
# Run the Raha and Baran baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/raha_baran benchmark/logs

echo "[raha_baran] repository root: $REPO_ROOT"
echo "[raha_baran] interpreter:     $PYTHON"
echo "[raha_baran] started:         $(date)"
echo "[raha_baran] isolated venv: ${RAHA_VENV:-unset}"
if [ -z "${RAHA_VENV:-}" ]; then
    echo "[raha_baran] RAHA_VENV is unset; the runner will record status=skipped"
fi

"$PYTHON" benchmark/MethodsRunScript/run_raha_baran/run_raha_baran_base.py "$@"

echo "[raha_baran] finished:        $(date)"
echo "[raha_baran] results:         benchmark/results/raha_baran/"
