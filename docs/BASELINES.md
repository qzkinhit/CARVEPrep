# Baselines and uniform strategies

[中文](BASELINES_zh.md)

Tables 1, 4, 9, 10 and 18 use the F2 interface in `posttrain/tabpfn_lane/f2_equal_budget_main.py`. The data split and preparation contract are in `posttrain/tabpfn_lane/common.py`. A preparation returns a table, labels and sample weights. Weight zero removes a record from training. The clean reference frame and the test split are separate (Appendix C.8).

Paths in the tables are relative to `benchmark/Methods/`. `posttrain/tabpfn_lane/baselines.py` maps method keys to their entry points. F2 passes the cleaning fraction (0.30 in the main setting) to the wrappers. Methods with a record cap can act on up to `ceil(0.30 n)` records in a pool of size `n`. The run lists in `run_carveprep/queues/` omit the [three Table 1 tags supplied as comparison CSVs](REPRODUCING.md#table-1-and-table-3). “None” in the last column means that the method uses no natural-language prompt.

Jellyfish runs locally by default. To run it on a remote GPU host, set `JELLYFISH_HOST` and `JELLYFISH_REMOTE_ROOT` to the host and working directory. The worker receives the dirty table, reference records, dependencies and column metadata. `JELLYFISH_GPU`, `JELLYFISH_PYTHON`, `JELLYFISH_HF_HOME` and `JELLYFISH_REPO` select the device, interpreter, model cache and Python import path.

## Cleaning

The original [Picket method](https://doi.org/10.1007/s00778-021-00699-w) (Liu, Zhou and Rekatsinas, 2022) filters training records by reconstruction loss. The implementation here reconstructs and repairs individual cells and retains the rows.

CARVEPrep-Cert builds its own candidates on 60% of the reference records. The remaining 40% supply the betting test. Its external Jellyfish candidate uses column statistics from the full reference set, as in the standalone baseline. Jellyfish leaves the label column unchanged.

| Method | Implementation | Inputs and operation | Key settings | Prompts |
|---|---|---|---|---|
| ActiveClean | `ActiveClean/activeclean.py`, `ActiveClean/activeclean_wrapper.py` | Dirty features and labels, dependencies and a labeled reference sample. Samples by gradient length and returns importance weights. | F2 uses the record budget, `oracle_aligned=False`. Standalone defaults: 20 calls, batches of 5, SGD log loss, `max_iter=5`. | None |
| Picket | `Picket/picket.py` | Reconstructs each masked column from summed embeddings of the other dirty columns. Replaces cells with high reconstruction loss. | Width 48, two linear/ReLU layers, 30 epochs, Adam at 0.005, categorical cap 200, threshold 8 times the median positive loss of the column. | None |
| Cleanlab | `Cleanlab/cleanlab.py`, `Cleanlab/cleanlab_wrapper.py` | Dirty features and labels. Ranks label issues by self-confidence, then fills the pruning budget in ascending confidence order. | Logistic regression, 300 iterations, up to 5 folds. Classes with fewer than 5 records are merged. `cleanlab.filter.find_label_issues` supplies the initial ranking when installed. The experiment environment has `cleanlab` 2.9.0. | None |
| PriorAlign | `PriorAlign/prioralign.py`, `PriorAlign/prior_align_wrapper.py` | Compares dirty and reference feature distributions. Greedily chooses imputation, clipping, duplicate removal or canonicalization to reduce mean Jensen–Shannon divergence. | `OBJECTIVE=prior`, at most 3 steps, robust z threshold 4, MAD scale 1.4826. | None |
| Raha+Baran | `RahaBaran/raha_baran.py`, `RahaBaran/raha_worker.py` | Raha detects and Baran corrects. `build_frame_labeler` uses reference domains, ranges and dependency majorities to label sampled dirty tuples. | 20 labeling calls per stage. `RAHA_LABELING_BUDGET` sets the budget. `RAHA_VENV` selects the environment with `raha`. | None |
| BoostClean | `BoostClean/boostclean.py`, `BoostClean/boostclean_worker.py` | Uses the dirty features and their labels to evaluate detector and repair combinations by validation accuracy. Returns the repaired training rows from ActiveDetect. | 5 boosting rounds, random forest with 10 trees and seed 0. `RAHA_VENV` selects the worker interpreter. | None |
| Jellyfish | `Jellyfish/jellyfish.py`, `Jellyfish/jellyfish_worker.py` | Uses a serialized dirty row, reference statistics and dependency mappings. Prescreens cells, detects errors, then imputes flagged values. | `NECOUDBFM/Jellyfish-7B`, batch 16, greedy decoding with 4 detection and 24 imputation tokens. To bound inference time, at most 1,200 screened cells per table reach the model in order of priority: missing values, dependency violations, values outside the reference domain, values outside the reference range. Cells of the same kind follow record order. The remaining screened cells take the dependency mapping or the column mode of the reference set, which gives most of the changed cells of the main comparison except on Beers and Breast Cancer. The worker option `--max-ed` sets the limit. Set `JELLYFISH_MODEL` for a local checkpoint. | `Jellyfish/jellyfish_worker.py`: `ed_prompt`, `di_prompt` and `column_knowledge` |

## Selection

The expanded pool in the third row of Table 3 applies eight rules at deletion fractions 0.05, 0.10, 0.15, 0.20, 0.25 and 0.30. These are the seven selection baselines (DSIR, EL2N, RHO-LOSS, reference likelihood, Data-OOB, herding and GraNd) plus forgetting. `GRID_SELECTION` in `posttrain/tabpfn_lane/common.py` uses `influence` for reference likelihood.

`selection/selection.py` encodes features and labels in a shared vocabulary, standardizes features using the training pool, and retains the first `max(1, round(0.70 n))` records in stable descending score order. The pool probe uses stratified three-fold logistic regression (`max_iter=300`) or a full-pool fit for small classes. Each row names its function in `selection/scorers.py`.

| Method | Implementation | Inputs and score | Key settings | Prompts |
|---|---|---|---|---|
| DSIR | `selection/scorers.py:score_dsir` | Serialized features of pool and reference records. Scores by the log ratio of their token distributions and samples by Gumbel top-k. | Unigrams and bigrams, 4,096 bins, add-one smoothing, run seed. | None |
| EL2N | `selection/scorers.py:score_el2n` | Pool probe probabilities and observed labels. Keeps larger Euclidean errors against one-hot labels. | Three-fold probe, 70% retained. | None |
| RHO-LOSS | `selection/scorers.py:score_rho_loss` | Pool features, labels and labeled reference frame. Subtracts the reference model's negative log likelihood from the pool probe loss. | Three-fold probe, reference logistic regression with 300 iterations, 70% retained. | None |
| Ref. likelihood (`influence`) | `selection/scorers.py:score_influence` | Fits the reference model and ranks dirty records by log probability of the observed label. | Reference logistic regression with 300 iterations, 70% retained. | None |
| Data-OOB | `selection/scorers.py:score_dataoob` | Dirty features and labels. Estimates each record's value by its fraction of correct out-of-bag predictions. | 50 size-`n` bootstrap samples, logistic regression with 300 iterations, 70% retained. | None |
| Herding | `selection/scorers.py:score_herding` | Standardized pool features. Selects records successively so the running feature mean approaches the pool mean. | Euclidean mean matching, 70% retained. | None |
| GraNd | `selection/scorers.py:score_grand` | Pool probe probabilities, features and labels. Scores by the negative product of prediction error norm and feature norm. | Three-fold probe, L2 norms, 70% retained. | None |

## Uniform strategies

The corresponding `run_*` functions in `posttrain/tabpfn_lane/common.py` are the F2 entry points. `carveprep/config/config.py` sets the evidence and weight defaults. `carveprep/core/adoption/candidate_policies.py` implements the shared repair and deletion operations.

| Strategy | Implementation and F2 entry | Inputs and operation | Key settings | Prompts |
|---|---|---|---|---|
| NoFix | `DoNothing/donothing.py`, `run_nofix` | Passes the dirty table and observed labels to training unchanged. | Weight 1 for every record. | None |
| RepairAll | `RepairAll/repairall.py`, `run_repairall` | Writes every candidate accepted by the structural gate on the dirty table and dependencies. | Zero cell prior, witness group at least 3, support 0.60, margin 0.15. | None |
| DeleteAll | `DeleteAll/deleteall.py`, `run_deleteall` | Uses the dirty table and dependencies to mark records with any structural suspect cell. | Weight 0 for marked records, 1 otherwise. | None |
| DownweightAll | `DownweightAll/downweightall.py`, `run_downweightall` | Uses the same structural suspect set as DeleteAll. | Weight `min_weight=0.25` for marked records, 1 otherwise. | None |
| RandomDelete | `RandomDelete/randomdelete.py`, `run_random_delete` | Samples row positions uniformly from the dirty pool. | Without replacement, run seed, `ceil(0.30 n)` zero weights. | None |
| StructuralOnly | `run_structural_only` | Ranks records by dependency scores plus a duplicate bonus and applies validated dependency repairs within the budget. | Deletes a selected record if at least two unresolved cell scores reach 0.5. | None |
