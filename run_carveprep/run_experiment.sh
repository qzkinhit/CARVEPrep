#!/bin/bash
# Run the selected experiment on the specified datasets, methods and seeds.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

EXP="${1:?experiment name: f1|f2|f3|f4|f5|f6|f7|f8ts|f8text}"
if [[ "$EXP" == f3 ]]; then
  MAX_ROWS="${MAX_ROWS:-600}"
  REFERENCE_ROWS="${REFERENCE_ROWS:-200}"
  DEVICE="${DEVICE:-cpu}"
  RHO="${RHO:-0.1}"
  DATASETS="${2:-hospitals,flights,tax,adult}"
  SEEDS="${4:-0,1,2}"
else
  DATASETS="${2:-hospitals}"
  SEEDS="${4:-0}"
fi
# Expand comma-separated lists into driver arguments.
DATASETS="${DATASETS//,/ }"
METHODS="${3:-}"; METHODS="${METHODS//,/ }"
SEEDS="${SEEDS//,/ }"
DEVICE="${DEVICE:-cuda}"
BACKEND="${BACKEND:-tabpfn_v2}"
RHO="${RHO:-0.4}"
MAX_ROWS="${MAX_ROWS:-2000}"
REFERENCE_ROWS="${REFERENCE_ROWS:-500}"
OUT_DIR="${OUT_DIR:-results_and_logs/cells}"
mkdir -p "$OUT_DIR/$EXP"
OUT="$OUT_DIR/$EXP/raw.csv"
LANE=posttrain/tabpfn_lane

case "$EXP" in
  f2)
    python $LANE/f2_equal_budget_main.py --datasets $DATASETS --seeds $SEEDS --rho "$RHO" \
      --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" --backend "$BACKEND" \
      --consumers train_set --artifacts_dir "$OUT_DIR/$EXP/artifacts" --out "$OUT" \
      --spectrum_fractions ${SPECTRUM:-0.05 0.1 0.15 0.2 0.25 0.3} \
      ${METHODS:+--methods $METHODS} ${EXTRA:-} ;;
  f1)
    python $LANE/f1_necessity_slope.py --datasets $DATASETS --seeds $SEEDS \
      --rhos ${RHOS:-0 0.1 0.2 0.3 0.4 0.5} --error_types ${ERROR_TYPES:-mixture label_noise fd_violation} \
      --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" --backend "$BACKEND" \
      --consumers support_set train_set --spectrum_fractions ${SPECTRUM:-0.05 0.1 0.15 0.2 0.25 0.3} \
      ${METHODS:+--strategies $METHODS} --out "$OUT" ${EXTRA:-} ;;
  f3)
    python $LANE/f3_blindness_watershed.py --datasets $DATASETS --seeds $SEEDS --rhos "$RHO" --max_rows "$MAX_ROWS" \
      --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" ${METHODS:+--arms $METHODS} ${LOO:+--loo} --out "$OUT" ${EXTRA:-} ;;
  f4)
    MODE="${MODE:-alternating}"
    FLAG=""; case "$MODE" in scheduled) FLAG="--scheduled";; prepare_once) FLAG="--prepare_once";;
      train_only) FLAG="--train_only";; union) FLAG="--union";; alternating) FLAG="";; *) echo "unknown MODE $MODE"; exit 1;; esac
    python $LANE/f4_closed_loop.py --datasets $DATASETS --seeds $SEEDS --rho "$RHO" \
      --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" --backend "$BACKEND" \
      --spectrum_fractions ${SPECTRUM:-0.05 0.1 0.15 0.2 0.25 0.3} \
      --rounds ${ROUNDS:-3} $FLAG --out "$OUT" ${EXTRA:-} ;;
  f7)
    python $LANE/f7_envelope.py --datasets $DATASETS --seeds $SEEDS --rho "$RHO" \
      --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" --backend "$BACKEND" \
      --spectrum_fractions ${SPECTRUM:-0.05 0.1 0.15 0.2 0.25 0.3} --out "$OUT" ${EXTRA:-} ;;
  f6)
    python $LANE/f6_joint.py --datasets $DATASETS --seeds $SEEDS --rho "$RHO" \
      --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" --backend "$BACKEND" \
      --spectrum_fractions ${SPECTRUM:-0.05 0.1 0.15 0.2 0.25 0.3} --grid "${GRID:-core}" \
      --artifacts_dir "$OUT_DIR/$EXP/artifacts" --out "$OUT" \
      ${METHODS:+--data_sides $METHODS} ${EXTRA:-} ;;
  f5)
    python $LANE/f5_action_ablation.py --datasets $DATASETS --seeds $SEEDS --rho "$RHO" \
      --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" --backend "$BACKEND" \
      ${METHODS:+--variants $METHODS} --out "$OUT" ${EXTRA:-} ;;
  f8ts)
    python $LANE/f2_equal_budget_main.py --datasets $DATASETS --seeds $SEEDS --rho "$RHO" \
      --max_rows "$MAX_ROWS" --reference_rows "$REFERENCE_ROWS" --device "$DEVICE" --backend "$BACKEND" \
      --consumers train_set --artifacts_dir "$OUT_DIR/$EXP/artifacts" --out "$OUT" \
      ${METHODS:+--methods $METHODS} ${EXTRA:-} ;;
  f8text)
    python posttrain/llm_lane/f8_text_equal_budget.py --seeds $SEEDS --rho "$RHO" --device "$DEVICE" \
      ${METHODS:+--methods $METHODS} --corpus ${CORPUS:-alpaca} --out "$OUT" ${EXTRA:-} ;;
  *) echo "unknown experiment $EXP" >&2; exit 1 ;;
esac
