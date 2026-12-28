#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p results_and_logs/paper
python paper_results/tools/summary.py --only main
python paper_results/tools/f3_summary.py paper_results/results_raw/evidence.csv results_and_logs/paper/evidence.csv
python run_carveprep/summarise_f0.py --raw paper_results/results_raw/screening --out results_and_logs/paper/axes.csv
python paper_results/tools/f0_pairs.py paper_results/results_raw/screening results_and_logs/paper/axes.csv results_and_logs/paper/screening_pairs.csv
python tools/summarize_runs.py --out_root results/extended_experiments/runs --dest results_and_logs/paper --groups e1 e1f e2 e3 e4 e4b e5a e5b e5c e6 e6z e7a e8b e11 e11b e12 e14 e15 e16icl e16 --pairs_file run_carveprep/queues/pairs.json --plain_tags ms --single_class_groups e8b --held_out_seeds 5 6 7 8 9 --held_out_groups e1f --boot 10000 --seed 0
python tools/tep_scenario_ranking.py --raw 'results/extended_experiments/runs/e8b/*/f2/raw.csv' --out_md results_and_logs/paper/tep_scenarios.md --out_csv results_and_logs/paper/tep_scenarios.csv
python tools/tep_balanced_accuracy_summary.py --raw 'results/extended_experiments/runs/e8/*/raw.csv' --recorded paper_results/results_raw/main_comparison/f8ts_merged.csv paper_results/results_raw/error_rate/validated/tep.csv --out_md results_and_logs/paper/tep_reevaluation.md --out_csv results_and_logs/paper/tep_reevaluation.csv
python tools/cost_summary.py --raw 'results/extended_experiments/runs/e1/*/f2/raw.csv' 'results/extended_experiments/runs/e7a/*/f2/raw.csv' --out_md results_and_logs/paper/cost.md --out_csv results_and_logs/paper/cost.csv
python tools/consumers/transfer_summary.py --raw results/extended_experiments/runs/e9a_e6/e9a_raw.csv --preds results/extended_experiments/runs/e9a_e6/preds --paper_f2 results_and_logs/paper/f2_merged.csv --out_md results_and_logs/paper/transfer.md --out_csv results_and_logs/paper/transfer.csv
python tools/consumers/tabicl_loop_summary.py --transfer_raw results/extended_experiments/runs/e9a_e6/e9a_raw.csv --loop 0:results/extended_experiments/runs/e9b 1:results/extended_experiments/runs/e9b_ms1 2:results/extended_experiments/runs/e9b_ms2 --loop_eval 0:results/extended_experiments/runs/e9b_eval_ms0/e9a_raw.csv 1:results/extended_experiments/runs/e9b_eval_ms1/e9a_raw.csv 2:results/extended_experiments/runs/e9b_eval_ms2/e9a_raw.csv --out_md results_and_logs/paper/tabicl_loop.md --out_csv results_and_logs/paper/tabicl_loop.csv
python tools/injection_census.py --out results_and_logs/paper/injection_census.jsonl --seeds 0 1 2 3 4
python tools/consumers/transfer_summary.py --raw results/extended_experiments/runs/e9a_ms/e9a_raw.csv --out_md results_and_logs/paper/transfer_ms.md --out_csv results_and_logs/paper/transfer_ms.csv
