#!/bin/bash
# Run the CARVEPrep baselines sequentially or in parallel.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="benchmark/logs"
PID_DIR="benchmark/logs/pids"

ALL_BASELINES=(
    "donothing" "repairall" "deleteall" "downweightall" "random_delete"
    "prior_align" "cleanlab" "activeclean" "picket" "raha_baran"
    "dsir" "el2n" "influence" "rho_loss"
)

show_help() {
    echo "Usage: bash benchmark/run_all.sh [options]"
    echo ""
    echo "Options:"
    echo "  --baseline <name>    run only this baseline (repeatable)"
    echo "  --dataset <name>     run only this dataset (repeatable)"
    echo "  --seeds \"0 1 2\"      seeds to run (default: the runner default)"
    echo "  --max_rows <n>       cap the records loaded per dataset"
    echo "  --parallel           run every selected baseline in the background"
    echo "  --list               list the baseline names"
    echo "  --status             show the baselines this suite is running"
    echo "  --stop               stop the baselines this suite started"
    echo "  --help               show this message"
}

BASELINES=()
DATASETS=()
SEEDS=""
MAX_ROWS="${MAX_ROWS:-}"
PARALLEL=false
ACTION="run"

while [[ $# -gt 0 ]]; do
    case $1 in
        --baseline) BASELINES+=("$2"); shift 2 ;;
        --dataset) DATASETS+=("$2"); shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --max_rows) MAX_ROWS="$2"; shift 2 ;;
        --parallel) PARALLEL=true; shift ;;
        --list) printf '%s\n' "${ALL_BASELINES[@]}"; exit 0 ;;
        --status) ACTION="status"; shift ;;
        --stop) ACTION="stop"; shift ;;
        --help|-h) show_help; exit 0 ;;
        *) echo "Unknown argument: $1"; show_help; exit 1 ;;
    esac
done

mkdir -p "$LOG_DIR" "$PID_DIR"

if [ "$ACTION" = "status" ]; then
    echo "=== baselines started by this suite ==="
    found=false
    for pidfile in "$PID_DIR"/*.pid; do
        [ -e "$pidfile" ] || continue
        name="$(basename "$pidfile" .pid)"
        pid="$(cat "$pidfile")"
        if kill -0 "$pid" 2>/dev/null; then
            echo "  running  $name (pid $pid, log $LOG_DIR/$name.log)"
        else
            echo "  finished $name (pid $pid, log $LOG_DIR/$name.log)"
        fi
        found=true
    done
    [ "$found" = false ] && echo "  none"
    exit 0
fi

if [ "$ACTION" = "stop" ]; then
    echo "=== stopping baselines started by this suite ==="
    for pidfile in "$PID_DIR"/*.pid; do
        [ -e "$pidfile" ] || continue
        name="$(basename "$pidfile" .pid)"
        pid="$(cat "$pidfile")"
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" && echo "  stopped $name (pid $pid)"
        else
            echo "  already gone $name (pid $pid)"
        fi
        rm -f "$pidfile"
    done
    exit 0
fi

[ ${#BASELINES[@]} -eq 0 ] && BASELINES=("${ALL_BASELINES[@]}")

RUN_ARGS=()
[ ${#DATASETS[@]} -gt 0 ] && RUN_ARGS+=(--datasets "${DATASETS[@]}")
[ -n "$SEEDS" ] && RUN_ARGS+=(--seeds $SEEDS)
[ -n "$MAX_ROWS" ] && RUN_ARGS+=(--max_rows "$MAX_ROWS")

echo "============================================================"
echo "CARVEPrep baseline suite"
echo "  repository root: $REPO_ROOT"
echo "  baselines:       ${BASELINES[*]}"
echo "  datasets:        ${DATASETS[*]:-runner default}"
echo "  seeds:           ${SEEDS:-runner default}"
echo "  mode:            $([ "$PARALLEL" = true ] && echo parallel || echo sequential)"
echo "============================================================"

failures=0
for baseline in "${BASELINES[@]}"; do
    script="benchmark/MethodsRunScript/run_${baseline}/run.sh"
    if [ ! -f "$script" ]; then
        echo "skipping $baseline: $script not found"
        failures=$((failures + 1))
        continue
    fi
    if [ "$PARALLEL" = true ]; then
        nohup bash "$script" "${RUN_ARGS[@]}" > "$LOG_DIR/${baseline}.log" 2>&1 &
        echo $! > "$PID_DIR/${baseline}.pid"
        echo "started $baseline (pid $(cat "$PID_DIR/${baseline}.pid"), log $LOG_DIR/${baseline}.log)"
    else
        echo ""
        echo ">>> $baseline"
        if bash "$script" "${RUN_ARGS[@]}" 2>&1 | tee "$LOG_DIR/${baseline}.log"; then
            echo "<<< $baseline done"
        else
            echo "<<< $baseline FAILED (see $LOG_DIR/${baseline}.log)"
            failures=$((failures + 1))
        fi
    fi
done

echo ""
echo "============================================================"
if [ "$PARALLEL" = true ]; then
    echo "all selected baselines started in the background"
    echo "  status: bash benchmark/run_all.sh --status"
    echo "  stop:   bash benchmark/run_all.sh --stop"
else
    echo "sequential run finished with $failures failure(s)"
fi
echo "============================================================"
exit "$failures"
