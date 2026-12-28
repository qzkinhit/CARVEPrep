# Experiment options

[中文](OPTIONS_zh.md)

The shell entry point is `run_carveprep/run_experiment.sh`. Drivers use `DEVICE`, `BACKEND`, `MAX_ROWS`, `REFERENCE_ROWS`, `RHO` and `OUT_DIR` as applicable. `SPECTRUM` sets the cleaning-fraction grid for F1, F2, F4, F6 and F7. `EXTRA` supplies driver arguments. Use one `--cfg` followed by space-separated `key=value` items. Defaults are in `carveprep/config/config.py`. The [run lists](../run_carveprep/queues/) omit [three Table 1 tags](REPRODUCING.md#table-1-and-table-3).

## Tabular experiments

The F2 driver is `posttrain/tabpfn_lane/f2_equal_budget_main.py`. The main tabular comparison uses `RHO=0.4`, a pool cap of 2,000, up to 500 reference records, and fractions 0.05 through 0.30 in steps of 0.05. Standard `f8ts` uses a single fraction of 0.30 without weighted ICL draws. The reference split and early stopping are described in Appendix C.8.

| Setting | Argument or configuration | Effect |
|---|---|---|
| Training repetitions | `--train_seeds 0 1 2` | Train three times on the same preparation. |
| Outputs | `--extended_logging`, `--artifacts_dir DIR`, `--tag NAME` | Write per-stage times, class metrics, prepared tables, action records and a grouping label. |
| Reference size | `--reference_subsample N` | Take a nested class-interleaved subset. Zero uses the entire frame. |
| Reference use | `--methods carveprep --append_reference` or `--methods ref_only nofix_plus_ref` | The first command also writes `carveprep_plus_ref`. Appended arms and `ref_only` train with `ref_fit` and stop on `ref_stop`, every fifth record within each class. |
| Reference noise | `--reference_noise R` | Corrupt the reference frame at rate `R`. |
| Error families | `--error_types`, `--inject_stats`, `--native_dirty` | Choose injected families, record their counts or read the paired dirty table. `label_pairflip` routes a label to its paired class. |
| Action-value trials | `--cfg value_inject_families=a+b` | Select the error families used for self-supervised trials. |
| Action menus | `--cfg action_menu=delete_only` | Choose `full`, `delete_only`, `no_downweight` or `no_repair`. |
| Candidate set | `--cfg candidate_pool=NAME` | `main` uses the shared candidates. `existing_only` removes record-wise allocations. `within_budget` caps affected records. |
| Cached preparations | `--absorb_cached ROOT...`, `--absorb_cached_methods` | Read aligned `train.csv` files under each root. `baselines_only` adds them to NoFix, `baselines_grid` also varies selection fractions and `union` combines them with the main pool. |
| External repairs | `--absorb_cached ROOT --absorb_cached_methods jellyfish raha_baran --cfg candidate_pool=within_budget external_repair_sources=jellyfish+raha_baran external_repair_capped=true` | Supply roots containing aligned NoFix, Jellyfish and Raha+Baran tables. Deletions and feature repairs share the record cap. |
| Adoption | `--cfg adoption_stage=icl_only` | Rank in context. `two_stage` also trains shortlisted candidates. `adoption_finalists` sets the shortlist size including NoFix. |
| Certified adoption | `--cfg adoption_rule=certified acceptance_fraction=0.4 adopt_eps=0.0` | Build CARVEPrep candidates on 60% of the reference records and run the betting test on 40%. Add Jellyfish with `--absorb jellyfish`. It uses full-reference column statistics and preserves labels. |
| Feedback | `MODE=union`, `ROUNDS=3`, `SPECTRUM=0.3` | Run the F4 loop of Algorithm 3 at the 0.3 record cap. Without `SPECTRUM` it uses the full fraction grid. |
| Training grid | `GRID=core` or `GRID=full` | Select the F6 grid in `posttrain/tabpfn_lane/f6_joint.py`. |

## Other inputs and consumers

- `posttrain/tabpfn_lane/eval_cached.py` reads `--cell METHOD=PATH` entries with prepared `train.csv` files and reports accuracy, balanced accuracy and class recalls.
- `posttrain/tabpfn_lane/gt_placement.py` reads `plan/`, `query/` and `truth/` under `results/extended_experiments/placement_inputs/`. `placement.txt` sets the model seeds and placement groups.
- `tools/consumers/transfer_eval.py` takes `--roots`, `--consumers`, `--model_seeds` and `--out_dir`. It writes `transfer_raw.csv` and `preds/`. The stored transfer files are named `e9a_raw.csv`. `tools/consumers/tabicl_in_loop.py` uses TabICL during preparation.
- On Alpaca, `ref_loss_delete` removes records in descending order of the base model's response loss conditional on the instruction and input. The separate `carveprep_delonly` control keeps only the deletions from the parent allocation on the same pool and seed. `posttrain/llm_lane/f8_text_equal_budget.py` runs the comparisons and `posttrain/llm_lane/text_value_probe_check.py` scores the text trials.
- `tools/adopted_actions.py` reads per-cell `records.csv`, `info.json` and `train.csv` from a run with artifacts enabled. The action counts are in `results/extended_experiments/summaries/adopted_actions.csv`.
