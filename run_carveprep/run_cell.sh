#!/bin/bash
# Run the tabular comparison and save the prepared tables and allocation records.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

DATASETS="${1:-${DATASETS:-hospitals}}"
METHODS="${2:-${METHODS:-carveprep}}"
SEEDS="${3:-${SEEDS:-0}}"
DEVICE="${DEVICE:-cuda}"
BACKEND="${BACKEND:-tabpfn_v2}"
RHO="${RHO:-0.4}"
MAX_ROWS="${MAX_ROWS:-2000}"
REFERENCE_ROWS="${REFERENCE_ROWS:-500}"
OUT_DIR="${OUT_DIR:-results_and_logs/cells}"
mkdir -p "$OUT_DIR"

python posttrain/tabpfn_lane/f2_equal_budget_main.py \
  --datasets $DATASETS --methods $METHODS --seeds $SEEDS --rho "$RHO" \
  --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" \
  --device "$DEVICE" --backend "$BACKEND" --consumers train_set \
  --artifacts_dir "$OUT_DIR/artifacts" --out "$OUT_DIR/raw.csv" ${EXTRA:-}
