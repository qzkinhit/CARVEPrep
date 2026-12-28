#!/bin/bash
# Run the RHO-LOSS baseline with the selected Python interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p benchmark/results/rho_loss benchmark/logs

echo "[rho_loss] repository root: $REPO_ROOT"
echo "[rho_loss] interpreter:     $PYTHON"
echo "[rho_loss] started:         $(date)"

"$PYTHON" benchmark/MethodsRunScript/run_rho_loss/run_rho_loss_base.py "$@"

echo "[rho_loss] finished:        $(date)"
echo "[rho_loss] results:         benchmark/results/rho_loss/"
