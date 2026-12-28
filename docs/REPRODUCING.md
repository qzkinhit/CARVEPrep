# Reproducing the paper

[中文](REPRODUCING_zh.md)

Run these commands from the repository root after [installation](../README.md#installation). The scripts read the stored records and write their outputs to `results_and_logs/`.

```bash
python -m pytest carveprep/tests -q -m "not slow"
bash run.sh smoke
bash paper_results/rebuild.sh
bash paper_results/analyses.sh
```

The two paper scripts run on CPU without model weights. `rebuild.sh` writes `table01.csv` through `table18.csv` (two files for Tables 11 and 18), the numerical panels of Figure 1, and PDF, SVG and PNG files for Figures 3–6 to `results_and_logs/paper/`. `analyses.sh` writes the paired comparisons, scenario rankings, cost and transfer summaries and injection counts there. The table files retain the precision of the calculations. A gain in pp is 100 times the accuracy difference.

## Exhibit index

`E` = `results/extended_experiments/runs`, `D` = `paper_results/results_raw`, `P` = `D/runs`, `M` = `D/main_comparison`, `R` = `D/error_rate`. Run-list names are relative to `run_carveprep/queues/`. The generated `results_and_logs/paper/run_files.csv` indexes inputs by directory. Braces denote a list of directories.

| Exhibit | Records or source | Rebuild from the repository root | Run lists or inputs |
|---|---|---|---|
| Table 1 · Multi-seed comparison | `E/{e1,e3,e16icl,e8}`, `D/comparison` | `bash paper_results/rebuild.sh` | `tabular.txt`, `tabular_absorb.txt`, `sensor_inputs.txt`, `tep_certified.txt`, `tep.txt` |
| Table 2 · Method taxonomy | `paper_results/metadata/table02.csv` | `bash paper_results/rebuild.sh` | Method descriptions, no training runs |
| Table 3 · Candidate sets | `E/{e1,e4}` | `bash paper_results/rebuild.sh` | `tabular.txt`, `main.txt`, `tabular_absorb.txt` |
| Table 4 · Selected runs and ranges | `P/e6` | `bash paper_results/rebuild.sh` | `main.txt`, tag `main` |
| Table 5 · Adult groups | `data/adult`, `P/e6/adult_carveprep` | `bash paper_results/rebuild.sh` | `main.txt`, Adult seed 1, `records.csv` |
| Table 6 · Pool size | `P/{e14scale,e2,e6}` | `bash paper_results/rebuild.sh` | `scale_methods.txt`, `scale_fourarm.txt`, `main.txt`, `fourarm_main.txt` |
| Table 7 · Modality comparison | `paper_results/metadata/table07.csv` | `bash paper_results/rebuild.sh` | Component descriptions, no training runs |
| Table 8 · Dataset sizes | `data/`, `tools/dataset_io.py`, `posttrain/llm_lane/text_data.py` | `bash paper_results/rebuild.sh` | Dataset files, Tax source size in `data/tax10k/rules.txt`, instruction split constants |
| Table 9 · Changes and costs | `P/e6`, `E/e1` | `bash paper_results/rebuild.sh` | `main.txt`, `tabular.txt` |
| Table 10 · Reference selection | `P/{e6,e13abs,e2,e22tep}`, `M`, `R/validated/tep.csv` | `bash paper_results/rebuild.sh` | `main.txt`, `fourarm_main.txt`, `sensor_inputs.txt`, `tep_certified.txt`, `tep_fourarm.txt`; `P/e13abs/*_cert`, `M/f8ts_merged.csv` |
| Table 11 · Reference sizes | `E/{e1,e2}` | `bash paper_results/rebuild.sh` | `tabular.txt`, `e2n25` through `e2nfull` |
| Table 12 · Action menus | `P/e1` | `bash paper_results/rebuild.sh` | `main.txt`, F2 menu and anchor runs |
| Table 13 · Error families | `E/{e1,e5a,e5b}` | `bash paper_results/rebuild.sh` | `tabular.txt` |
| Table 14 · Computation | `E/{e1,e7a,e16icl}` | `bash paper_results/rebuild.sh` | `tabular.txt`, `tabular_absorb.txt` |
| Table 15 · Transfer | `E/e9a_e6` | `bash paper_results/rebuild.sh` | `consumers.txt`, `e9a_raw.csv` and `preds/` |
| Table 16 · Repair placement | `E/e15`, `results/extended_experiments/placement_inputs` | `bash paper_results/rebuild.sh` | `placement.txt`, fixed policies and 32 masks per count |
| Table 17 · Instruction text | `E/e10` | `bash paper_results/rebuild.sh` | `text.txt`, `e10_text_*` |
| Table 18 · Held-out seeds | `E/e1f` | `bash paper_results/rebuild.sh` | `tabular.txt`, `pairs.json`, data seeds 5–9 |
| Figure 1 · Motivation | `D/{motivation,controls}`, `P/e2` | `bash paper_results/rebuild.sh` | `states.csv`, `ideal_shard_*.csv`, placement records, `fourarm_main.txt`; [figure](../paper_results/figures/motivation.png) |
| Figure 2 · Framework | `paper_results/figures/framework.pdf` | `pdftoppm -scale-to-x 1800 -scale-to-y -1 -png -singlefile paper_results/figures/framework.pdf docs/figures/framework` | Vector artwork, Poppler renderer |
| Figure 3 · Effects | `R/validated/f1`, `P/{e1,e2,e3,e22tep}` | `bash paper_results/rebuild.sh` | F1 CSVs, `main.txt`, `fourarm_main.txt`, `tep_fourarm.txt`, `P/e3/*_union/f4` |
| Figure 4 · Gains | `P/e6`, `M/f8ts_merged.csv`, `R/validated/tep.csv` | `bash paper_results/rebuild.sh` | `main.txt`, `sensor_inputs.txt`, single-run sensor measurements |
| Figure 5 · Contrasts | `E/e14` | `bash paper_results/rebuild.sh` | `tabular.txt`, CARVEPrep and eleven F5 variants, three training runs per table |
| Figure 6 · Studies | `P/{e0,e1,e2,e3,e5b,e6,e7env,e9rep,e13abs}` | `bash paper_results/rebuild.sh` | `main.txt`, `fourarm_main.txt`, F4 and F7 records, candidate scores in `info.json`, certified runs |

## Run records and aggregation

Across the CSVs, `dataset` identifies the table or fault scenario, `seed` the data split and corruption, `train_seed` the training repetition, `rho` the injection rate and `error_type` the corruption family. `consumer`, `regime`, `method`, `tag` and `chosen_policy` identify the downstream use, training setting, preparation, run group and adopted policy. `status` and `error` describe the run outcome. `wall_seconds`, `prep_seconds` and `train_seconds` give elapsed, preparation and training time.

### Table 1 and Table 3

Table 1 averages training repetitions within each data seed, seeds within each dataset, then datasets. `D/comparison/cert_tabular.csv` supplies 90 tabular CARVEPrep-Cert runs (`test_acc_exact`). `within_b_tep.csv` and `er_tep.csv` supply 18 TEP runs each. Their tags (`table1_cert`, `tep_within_budget`, `tep_er`) have no entries in the run lists. The other panels use `E/{e1,e3,e16icl,e8}`. TEP holds out the last 29 samples of each 96-sample block for testing.

- `n_rows`, `n_test` and `n_ref_used` count training, test and reference records. `n_ref_used` is the full reference set, before the 60/40 split of held-out acceptance. `ref_acc` scores the selected checkpoint (`best_epoch`). `test_acc`, `balanced_acc` and `macro_f1` are held-out metrics. Suffixes `_exact` and `_fraction` give the score before display rounding and its rational form. `n_candidates`, `finalists` and `probe_runs` describe the search pool, shortlisted policies and evaluation count.
- `n_acted` counts affected records. `n_repaired`, `n_deleted` and `n_downweighted` count actions. `n_repair_downweighted` or `n_repair_and_downweight` counts overlaps. `cells_changed` counts edits. `n_repaired_retained` and `n_repaired_cells_retained` count repaired rows and cells kept for training. `mis_rewrite_rate` measures the share of edits that differ from the true value. `n_gt_records` is blank in the main run records. Table 9 derives GT (Adult) from split sizes in `build_paper_tables.py`. `cell_err_rate` and `label_err_rate` describe corruption in the training pool. `ref_` denotes reference corruption. `inject_detail` gives counts by corruption family.
- `test_counts` gives the true class sizes (29 normal and 261 faulty), `pred_counts` the predicted totals and `correct_counts` the class hits. Let `C` be `test_correct` or the nearest integer to `n_test * test_acc`. For `E/e8`, normal hits are `(C + pred_counts["0"] - 261) / 2`. Faulty hits are the remainder of `C`. ER records the hits directly. For within-budget runs, the two stored scores uniquely determine the integer hits on this split. `tools/tep_balanced_accuracy_summary.py` averages the two class recalls before averaging runs. `E/e8b` supplies the 21-scenario study. Table 10 uses ordinary accuracy throughout.

CARVEPrep-Cert uses 60% of the reference records to build its own candidates and 40% for the betting test. Both splits enter feature encoding. Development scores select finalists and acceptance scores decide adoption. The Jellyfish candidate uses column statistics from the full reference set and leaves the label column unchanged. Table 3, row 3 expands the pool with the seven selection baselines plus forgetting, each at six fractions (see [baselines](BASELINES.md#selection)).

### From evidence to the training table

The tabular checks cover missing values, formats, typos and numerical anomalies. Format repairs can strip prefixes. Within a dependency group, a tie for first flags all observed values; a unique leader flags only the other observed values. A suspect determinant blocks repairs of dependency violations but not fills for missing values.

The tabular action-value trials inject errors into the working table. Both prior features are zero during fitting. A repair trial replaces the treated rows in the original encoding with their rows from a separately encoded, fully repaired pool. The reference and untreated rows keep their original codes.

For an adopted record-wise allocation, CARVEPrep rebuilds the final table at the selected cleaning fraction using the evidence rule (Appendix D.3). Within the budget, it deletes eligible records with a rejected label or at least two unresolved structural cells, repairs those with a validated value and no unresolved structural cell, and downweights the rest.

Weighted support and context draws use record weights as base probabilities. When possible, each class is then filled to two records, taking the highest remaining positive weights first. In Figure 6(d), Top5 takes five rather than three candidates by score before adding NoFix and the mandatory policies. Figure 6(g) shows the peak betting statistic, including its initial value of one.

### Appendix C.1: dependency evidence

`analyses.sh` reads `D/evidence.csv` and writes `evidence.csv` per dependency and `evidence_groups.csv` by group size. `fd` identifies a dependency with determinant `lhs` and dependent attribute `rhs`. For each `arm`, `recall_at_budget` is the fraction of `n_viol` injected violations found at the detection budget. `cond_entropy_nats` measures conditional entropy and `median_group_size` the median number of rows per determinant value. Average each statistic over seeds before splitting dependencies at mean median size greater than one.

Run the same four tables and three seeds on CPU:

```bash
LOKY_MAX_CPU_COUNT=1 python -m posttrain.tabpfn_lane.f3_blindness_watershed --out results_and_logs/f3/raw.csv
python paper_results/tools/f3_summary.py results_and_logs/f3/raw.csv results_and_logs/f3/summary.csv
```

`bash run_carveprep/run_experiment.sh f3` runs the same design under `results_and_logs/cells/f3/`: Hospitals, Flights, Tax and Adult, each with seeds 0, 1 and 2. Each 600-row sample yields 180 test rows, 168 reference rows and 252 training rows. At `rho=0.1` each dependency receives 25 violations. A fixed descending comparison network orders tied scores at the budget boundary.

### Appendix C.5: instruction text

Table 8 reports the [source split](https://huggingface.co/datasets/tatsu-lab/alpaca#data-splits) of 52,002 records and a training pool of 3,500. The experiment draws 5,000 records and uses 3,500 for training, 200 for reference and 500 for testing. `rebuild.sh` averages `D/alpaca.csv` by method into `alpaca.csv`. `test_nll` is the held-out response loss. The action columns count records per seed. The deletion control `ref_loss_delete` ranks records by decreasing base-model response loss given the instruction and input. The evidence rule deletes up to 30% of the training records and applies verified repairs to the retained ones (`repair_free_budget=true`). Table 17 uses the separate runs in `E/e10`, where `chosen_policy` names the adopted preparation.

### Figure 1 and Appendix C.6: Flights

`D/motivation/states.csv` lists 9,681 policies. `candidate_id` and `strategy_hash` join each policy to its measurement in `ideal_shard_*.csv` for the 192 selected points. `family`, `repair_order`, `repair_fraction`, `delete_fraction` and `beta` describe the rule, ordering, action fractions and suspect weight. `kappa` is residual error mass, `eta` effective coverage and `n_kept` the positive-weight count. `selected` and `selection_order` mark the surface sample. `ideal_test_acc` scores a policy on the test set. `checkpoint_acc` scores its checkpoint on the reference set. `retrospective_evaluation` and `not_deployable` mark retrospective surface measurements.

The five displayed accuracies use the expanded encoder in `D/controls/`: `uniform.csv` and `mixed.csv` at `model_seed=0`, and the lowest-accuracy placement in `placements_8449.csv` (smallest `subset_seed` breaks ties). `placements_91.csv` supplies the other mixed-policy control. `run_id`, `role`, `trial_seed`, `model_seed` and `subset_seed` identify the run, comparison arm and random draws. `target_candidate_id` and `target_kappa` identify the matched policy and residual mass. `oracle_*` counts truth accesses and edits by cell, record or label. `*_oov_repair_cells` counts edits outside each encoder's vocabulary. `test_correct / test_rows` gives test accuracy. `reference_acc` scores the checkpoint, `mixed_reference_acc` is the mixed comparator's test score, `mixed_minus_gt` its difference from the placement and `comparison` the outcome. `reuse_completed_trial` denotes reuse of the same draw. Fields ending in `_sha256` identify the mask, table, encoder or protocol used in the run.

`rebuild.sh` writes `figure01_space.csv`, `surface_interactions.csv`, `figure01_policies.csv`, `placement_comparisons.csv` and the Beers panel `figure01_beers.csv`. Table 16 uses the separate repeated experiments in `E/e15`.

### Appendix C.7: coordinate screening

In `D/screening/`, `stage` distinguishes in-context scoring from fine-tuning, `sample` indexes allocations, `strategy` identifies a uniform anchor or sampled allocation, and `accuracy` scores it. `cell_purity` and `label_purity` are weighted correct shares. `residual_error_mass` covers features and `residual_error_mass_all` includes labels. `witness_reach` measures coverage of directed witnesses. `sample_retention`, `variance_retention`, `ess_ratio` and `class_balance` measure retained weight, relative feature variance, relative effective sample size and class-distribution overlap. `retained_signal` and `prior_mass_retained` track retained reducible signal and prior mass. `harm_removed` and `harm_kept` split contaminated-record mass. `collateral` and `signal_kept` split clean-record mass.

`analyses.sh` computes `axes.csv` from the four uniform coordinates and `screening_pairs.csv` from scored samples. `file`, `axis_x`, `axis_y` and `n` identify the input, coordinate pair and sample count. `admissible` means all four anchors are distinct. `r2` is the quadratic fit with interaction, and `rho_x`, `rho_y` are Spearman correlations with accuracy. `screening_pairs_rank.csv` gives mean and minimum fit, file count and joint admissibility across in-context configurations. `screening_counts.csv` gives totals by pair. The two matching files in `paper_results/results_summary/` are reference outputs.

## Selection and run groups

The fixed data split uses seed 1 for Adult and Flights, 0 for the other tables. `tools/select_runs.py` chooses the highest reference accuracy and then the smallest training seed. For the four arms, `tools/four_arms.py:best_row` implements the fixed order of the remaining rules: after reference accuracy, prefer the fixed rule (`e10_lr1e-05_full_k1`, or `e10_lr1e-05` on TEP), then fewer epochs, smaller learning rate, full parameters before LoRA, fewer estimators and smaller training seed. The two searches use the common grid. Table 18 uses 10,000 paired bootstrap draws with base seed 0 in `tools/summarize_runs.py`.

- `e1` groups the multi-seed comparison under `E` and the action menus under `P`.
- `e6` groups reference-noise runs under `E` and fixed-split method runs under `P`.
- F0 screens quality-state axes in `posttrain/tabpfn_lane/f0_state_screening.py`. `paper_results/tools/f0_pairs.py` ranks pairs of axes.
- F1 measures accuracy as the error rate varies.
- F2 compares preparations on shared splits and trains the downstream model.
- F3 measures detection recall on injected dependency violations.
- F4 alternates preparation and training (Section 3.3, Algorithm 3). In union mode the incumbent competes with the new candidates against NoFix. The winner is retained. The shuffled control permutes the updated prior.
- F5 compares eleven procedures with CARVEPrep (Figure 5). Deletion only runs selection independently and keeps that run's deletions. Evidence rule builds record-wise candidates without learned action values. LoRA fit trains 184,320 of 7,428,874 parameters.
- F6 evaluates training rules on the original and prepared data.
- F7 scores the candidate preparations available to each action menu.
- F8 runs the sensor (`f8ts`) and instruction (`f8text`) extensions of Appendix C.5.

## Running experiments

`run_carveprep/run_experiment.sh` takes a driver, datasets, methods and data seeds. Lists use commas. F0 runs directly as a Python module. Each line in a `.txt` run list has the form `name|command`. Run the command after the first separator from the repository root. `main.txt` and `tabular.txt` write the prepared tables used by `tabular_absorb.txt` and `consumers.txt`. For the six sensor scenarios, run `sensor_inputs.txt` and `tep_certified.txt` before the `e8_` entries of `tep.txt`. The F8 cells use `TEP_RUN_DIR` (default `results_and_logs/sensor_comparison`). The `e8b_` entries run the 21 scenarios directly. `text.txt` uses the Alpaca pool and Qwen checkpoint. The training commands use the configured model weights and device. See [options](OPTIONS.md) and [baseline environments](BASELINES.md).

`paper_results/tools/summary.py` builds the intermediate tables. `paper_results/tools/tables.py` assembles the panels. The individual figure scripts are `effects.py`, `gains.py`, `contrasts.py` and `studies.py` in `paper_results/figures/scripts/`. Their invocation order and output paths are in `paper_results/rebuild.sh`.

## Appendix analyses

`bash paper_results/analyses.sh` also summarizes the Appendix C.9 controls. `E/e6z` uses an uncorrupted reference set, `E/e6` varies reference corruption, and `E/e11b` holds out 40% of the reference records for bootstrap adoption. `E/e11` uses certified adoption within the record budget. `E/e12` uses the evidence rule and `E/e16` uses two-stage adoption for external repairs.

For the multi-seed baseline pool, `E/e4` contains the five seeds for each dataset. `E/e4b` supplies the full candidate set for Adult seeds 2 and 3 and Tax seed 2, with rows removed by BoostClean represented by zero weights. For this comparison use the `e4_baselines_only` rows and take one set of three training runs per dataset and data seed. Table 3 uses the fixed data splits in `E/e4`.

`E/e9a_ms/e9a_raw.csv` gives the five-seed transfer results (`transfer_ms.csv`). The test-record intervals for the Table 15 comparison in Appendix C.9 use the predictions in `E/e9a_e6/preds`. The TabICL runs use `E/e9b`, `E/e9b_ms1`, `E/e9b_ms2` and their corresponding evaluation directories. The instruction scoring checks in Appendix C.5 use `E/e10/*/check.json`.
