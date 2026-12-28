#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p results_and_logs/paper
python paper_results/tools/summary.py
python paper_results/tools/tables.py
python paper_results/figures/scripts/effects.py
python paper_results/figures/scripts/gains.py
python paper_results/figures/scripts/contrasts.py results/extended_experiments/runs/e14 results_and_logs/paper/contrasts
python paper_results/figures/scripts/studies.py
