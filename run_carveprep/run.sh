#!/bin/bash
# Run installation checks, CPU smoke tests or local tabular experiments.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
PY="${PY:-python}"
MODE="${1:-smoke}"
LANE=posttrain/tabpfn_lane

case "$MODE" in
setup)
  $PY -m pip install -r requirements.txt
  $PY -m pytest carveprep/tests -q -m "not slow"
  $PY -c "from tools.dataset_io import load_dataset; [print(n, load_dataset(n, max_rows=50).shape) for n in ['hospitals','flights','beers','tax','adult']]"
  ;;
smoke)
  LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m pytest \
    carveprep/tests/test_smoke_end_to_end.py carveprep/tests/test_generate_csv.py -q
  ;;
local)
  DATASETS="${DATASETS:-hospitals flights beers tax adult breast_cancer}"
  SEEDS="${SEEDS:-0 1 2}"; DEVICE="${DEVICE:-cpu}"; BACKEND="${BACKEND:-lightgbm}"
  OUT="${OUT:-results_and_logs/local}"; mkdir -p "$OUT"
  $PY $LANE/f2_equal_budget_main.py --datasets $DATASETS --seeds $SEEDS --rho 0.2 \
      --max_rows "${MAX_ROWS:-1000}" --device "$DEVICE" --backend "$BACKEND" \
      --consumers train_set support_set --out "$OUT/f2_raw.csv"
  $PY run_carveprep/generate_csv.py --raw "$OUT" --out "$OUT/summary"
  ;;
*)
  echo "unknown mode $MODE; one of setup smoke local"; exit 1 ;;
esac
