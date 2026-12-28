# 复现论文结果

[English](REPRODUCING.md)

完成[安装](../README_zh.md#安装)后，在仓库根目录运行以下命令。脚本读取仓库中保存的记录，结果写入 `results_and_logs/`。

```bash
python -m pytest carveprep/tests -q -m "not slow"
bash run.sh smoke
bash paper_results/rebuild.sh
bash paper_results/analyses.sh
```

后两个脚本在 CPU 上运行，不需要模型权重。`rebuild.sh` 向 `results_and_logs/paper/` 写入 `table01.csv` 至 `table18.csv`（表 11 和表 18 各有两个文件）、图 1 的数值面板，以及图 3–6 的 PDF、SVG 和 PNG 文件。`analyses.sh` 在同一目录写入配对比较、故障场景排名、代价与迁移汇总以及注错计数。表格文件保留计算时的精度。以 pp 表示的增益等于准确率之差乘以 100。

## 表图索引

`E` = `results/extended_experiments/runs`，`D` = `paper_results/results_raw`，`P` = `D/runs`，`M` = `D/main_comparison`，`R` = `D/error_rate`。运行清单的文件名相对于 `run_carveprep/queues/`。生成的 `results_and_logs/paper/run_files.csv` 按目录列出输入文件。花括号表示一组目录。

| 表图 | 记录或来源 | 在仓库根目录运行 | 运行清单或输入 |
|---|---|---|---|
| 表 1 · 多种子比较 | `E/{e1,e3,e16icl,e8}`、`D/comparison` | `bash paper_results/rebuild.sh` | `tabular.txt`、`tabular_absorb.txt`、`sensor_inputs.txt`、`tep_certified.txt`、`tep.txt` |
| 表 2 · 方法分类 | `paper_results/metadata/table02.csv` | `bash paper_results/rebuild.sh` | 方法说明，不含训练运行 |
| 表 3 · 候选集 | `E/{e1,e4}` | `bash paper_results/rebuild.sh` | `tabular.txt`、`main.txt`、`tabular_absorb.txt` |
| 表 4 · 选中的运行与范围 | `P/e6` | `bash paper_results/rebuild.sh` | `main.txt`，标签 `main` |
| 表 5 · Adult 分组 | `data/adult`、`P/e6/adult_carveprep` | `bash paper_results/rebuild.sh` | `main.txt`，Adult 种子 1，`records.csv` |
| 表 6 · 数据池规模 | `P/{e14scale,e2,e6}` | `bash paper_results/rebuild.sh` | `scale_methods.txt`、`scale_fourarm.txt`、`main.txt`、`fourarm_main.txt` |
| 表 7 · 数据类型比较 | `paper_results/metadata/table07.csv` | `bash paper_results/rebuild.sh` | 组件说明，不含训练运行 |
| 表 8 · 数据集规模 | `data/`、`tools/dataset_io.py`、`posttrain/llm_lane/text_data.py` | `bash paper_results/rebuild.sh` | 数据文件，`data/tax10k/rules.txt` 中的 Tax 来源规模，指令数据的划分常数 |
| 表 9 · 改动与代价 | `P/e6`、`E/e1` | `bash paper_results/rebuild.sh` | `main.txt`、`tabular.txt` |
| 表 10 · 按参照集选择 | `P/{e6,e13abs,e2,e22tep}`、`M`、`R/validated/tep.csv` | `bash paper_results/rebuild.sh` | `main.txt`、`fourarm_main.txt`、`sensor_inputs.txt`、`tep_certified.txt`、`tep_fourarm.txt`、`P/e13abs/*_cert`、`M/f8ts_merged.csv` |
| 表 11 · 参照集规模 | `E/{e1,e2}` | `bash paper_results/rebuild.sh` | `tabular.txt`，`e2n25` 至 `e2nfull` |
| 表 12 · 动作集合 | `P/e1` | `bash paper_results/rebuild.sh` | `main.txt`，F2 动作集合与锚点运行 |
| 表 13 · 错误类型 | `E/{e1,e5a,e5b}` | `bash paper_results/rebuild.sh` | `tabular.txt` |
| 表 14 · 计算代价 | `E/{e1,e7a,e16icl}` | `bash paper_results/rebuild.sh` | `tabular.txt`、`tabular_absorb.txt` |
| 表 15 · 迁移 | `E/e9a_e6` | `bash paper_results/rebuild.sh` | `consumers.txt`，`e9a_raw.csv` 与 `preds/` |
| 表 16 · 修复位置 | `E/e15`、`results/extended_experiments/placement_inputs` | `bash paper_results/rebuild.sh` | `placement.txt`，固定策略，每种修复数量 32 个掩码 |
| 表 17 · 指令文本 | `E/e10` | `bash paper_results/rebuild.sh` | `text.txt`、`e10_text_*` |
| 表 18 · 留出种子 | `E/e1f` | `bash paper_results/rebuild.sh` | `tabular.txt`、`pairs.json`，数据种子 5–9 |
| 图 1 · 动机 | `D/{motivation,controls}`、`P/e2` | `bash paper_results/rebuild.sh` | `states.csv`、`ideal_shard_*.csv`、修复位置记录、`fourarm_main.txt`，[原图](../paper_results/figures/motivation.png) |
| 图 2 · 框架 | `paper_results/figures/framework.pdf` | `pdftoppm -scale-to-x 1800 -scale-to-y -1 -png -singlefile paper_results/figures/framework.pdf docs/figures/framework` | 矢量原图，用 Poppler 渲染 |
| 图 3 · 效果 | `R/validated/f1`、`P/{e1,e2,e3,e22tep}` | `bash paper_results/rebuild.sh` | F1 的 CSV 文件、`main.txt`、`fourarm_main.txt`、`tep_fourarm.txt`、`P/e3/*_union/f4` |
| 图 4 · 增益 | `P/e6`、`M/f8ts_merged.csv`、`R/validated/tep.csv` | `bash paper_results/rebuild.sh` | `main.txt`、`sensor_inputs.txt`，单次运行的传感器结果 |
| 图 5 · 策略对比 | `E/e14` | `bash paper_results/rebuild.sh` | `tabular.txt`，CARVEPrep 与 11 种 F5 变体，每张表训练三次 |
| 图 6 · 专项研究 | `P/{e0,e1,e2,e3,e5b,e6,e7env,e9rep,e13abs}` | `bash paper_results/rebuild.sh` | `main.txt`、`fourarm_main.txt`、F4 与 F7 记录、`info.json` 中的候选得分、认证采纳的运行 |

## 运行记录与汇总方式

各 CSV 中，`dataset` 为数据表或故障场景，`seed` 为数据划分与注错的种子，`train_seed` 为训练重复的编号，`rho` 为注错率，`error_type` 为错误类型。`consumer`、`regime`、`method`、`tag` 和 `chosen_policy` 分别为下游用途、训练设置、准备方法、运行分组和采纳的策略。`status` 与 `error` 说明运行结果。`wall_seconds`、`prep_seconds` 和 `train_seconds` 为总耗时、准备耗时和训练耗时。

### 表 1 与表 3

表 1 先在每个数据种子内对训练重复取平均，再在每个数据集内对种子取平均，最后对数据集取平均。`D/comparison/cert_tabular.csv` 提供 90 次表格数据上的 CARVEPrep-Cert 运行（`test_acc_exact`）。`within_b_tep.csv` 和 `er_tep.csv` 各提供 18 次 TEP 运行。这三组的标签（`table1_cert`、`tep_within_budget`、`tep_er`）在运行清单中没有对应条目。其余面板使用 `E/{e1,e3,e16icl,e8}`。TEP 将每个 96 条样本块的最后 29 条留作测试。

- `n_rows`、`n_test` 和 `n_ref_used` 为训练、测试和参照记录数。`n_ref_used` 是完整参照集的规模，即留出验收做 60/40 划分之前的数量。`ref_acc` 为选中检查点（`best_epoch`）的得分。`test_acc`、`balanced_acc` 和 `macro_f1` 为测试集指标。后缀 `_exact` 和 `_fraction` 表示显示取整之前的得分及其分数形式。`n_candidates`、`finalists` 和 `probe_runs` 说明搜索池、入围策略和评估次数。
- `n_acted` 为受影响的记录数。`n_repaired`、`n_deleted` 和 `n_downweighted` 为各动作的记录数。`n_repair_downweighted` 或 `n_repair_and_downweight` 为同时修复和降权的记录数。`cells_changed` 为改动的单元格数。`n_repaired_retained` 和 `n_repaired_cells_retained` 为修复后保留用于训练的行数和单元格数。`mis_rewrite_rate` 为改动后与真值不同的比例。`n_gt_records` 在主运行记录中为空，表 9 的 GT (Adult) 由 `build_paper_tables.py` 根据划分规模推出。`cell_err_rate` 和 `label_err_rate` 描述训练池中的错误。前缀 `ref_` 表示参照集中的错误。`inject_detail` 按错误类型给出数量。
- `test_counts` 为真实的类别数量（正常 29 条，故障 261 条），`pred_counts` 为预测的类别总数，`correct_counts` 为各类预测正确的数量。记 `C` 为 `test_correct`，没有该字段时取最接近 `n_test * test_acc` 的整数。对 `E/e8`，正常类的正确数为 `(C + pred_counts["0"] - 261) / 2`，`C` 的其余部分为故障类的正确数。ER 直接记录各类正确数。对预算内的运行，在这一划分上可由保存的两个得分唯一确定正确数的整数值。`tools/tep_balanced_accuracy_summary.py` 先对两类召回率取平均，再对运行取平均。`E/e8b` 提供 21 个场景的结果。表 10 全部使用普通准确率。

CARVEPrep-Cert 用 60% 的参照记录构造自身候选，用 40% 做投注检验。两部分都参与特征编码。开发部分的得分决定入围策略，验收部分的得分决定是否采纳。Jellyfish 候选使用完整参照集的列统计量，并且不改动标签列。表 3 第三行在候选池中加入七种选择类对照方法和遗忘计数，各用六个比例（见[对照方法](BASELINES_zh.md#选择)）。

### 从证据到训练表

表格数据的检查包括缺失值、格式、拼写错误和数值异常。格式修复可能会去掉前缀。在一个依赖分组内，若最高频取值并列，则标记所有观测值。若最高频取值唯一，则只标记其余观测值。决定属性的单元格可疑时，不执行针对依赖违反的修复，但仍可填补缺失值。

表格数据的动作价值试验向工作表注入错误。拟合时两个先验特征均为零。修复试验先对全部修复后的数据池单独编码，再用其中对应的行替换原编码中受处理的行。参照记录和未处理的行保留原编码。

对于采纳的逐记录分配，CARVEPrep 按选定的清洗比例，用证据规则重新生成最终表（附录 D.3）。在预算内，标签被拒或至少有两个未解决结构单元格的合格记录被删除，有验证值且没有未解决结构单元格的记录被修复，其余记录被降权。

加权的支持集与上下文抽样以记录权重作为基础概率。条件允许时，每个类别随后补足到两条记录，优先取剩余记录中正权重最高的。在图 6(d) 中，Top5 按得分取五个而不是三个候选，再加入 NoFix 和必选策略。图 6(g) 给出投注统计量的峰值，其初始值 1 也计算在内。

### 附录 C.1：依赖证据

`analyses.sh` 读取 `D/evidence.csv`，按依赖写出 `evidence.csv`，按分组大小写出 `evidence_groups.csv`。`fd` 表示一个依赖，`lhs` 为决定属性，`rhs` 为被决定属性。对每个 `arm`，`recall_at_budget` 是在检测预算内找到的违反占 `n_viol` 个注入违反的比例。`cond_entropy_nats` 为条件熵，`median_group_size` 为每个决定属性取值对应行数的中位数。先对种子取平均，再按分组大小中位数的均值是否大于 1 划分依赖。

在 CPU 上用同样的四张表和三个种子运行：

```bash
LOKY_MAX_CPU_COUNT=1 python -m posttrain.tabpfn_lane.f3_blindness_watershed --out results_and_logs/f3/raw.csv
python paper_results/tools/f3_summary.py results_and_logs/f3/raw.csv results_and_logs/f3/summary.csv
```

`bash run_carveprep/run_experiment.sh f3` 运行同样的设计，结果写入 `results_and_logs/cells/f3/`，数据表为 Hospitals、Flights、Tax 和 Adult，各用种子 0、1 和 2。每个 600 行的样本分为 180 行测试、168 行参照和 252 行训练。在 `rho=0.1` 下，每个依赖注入 25 个违反。预算边界上得分相同时，由固定的降序比较网络决定次序。

### 附录 C.5：指令文本

表 8 列出[来源数据集](https://huggingface.co/datasets/tatsu-lab/alpaca#data-splits)的 52,002 条记录和 3,500 条的训练池。实验抽取 5,000 条记录，其中 3,500 条用于训练，200 条作参照，500 条用于测试。`rebuild.sh` 将 `D/alpaca.csv` 按方法取平均，写入 `alpaca.csv`。`test_nll` 为测试集上的回复损失。动作列为每个种子的记录数。删除对照 `ref_loss_delete` 按给定指令和输入时基模型的回复损失从高到低对记录排序。证据规则最多删除 30% 的训练记录，并对保留的记录应用经验证的修复（`repair_free_budget=true`）。表 17 使用 `E/e10` 中另外的运行，其中 `chosen_policy` 为采纳的准备方案。

### 图 1 与附录 C.6：Flights

`D/motivation/states.csv` 列出 9,681 个策略。对选中的 192 个点，`candidate_id` 和 `strategy_hash` 将策略与 `ideal_shard_*.csv` 中的实测值对应。`family`、`repair_order`、`repair_fraction`、`delete_fraction` 和 `beta` 描述规则、排序、动作比例和可疑记录的权重。`kappa` 为剩余错误量，`eta` 为有效覆盖率，`n_kept` 为正权重记录数。`selected` 和 `selection_order` 标出曲面的采样点。`ideal_test_acc` 为策略在测试集上的得分，`checkpoint_acc` 为其检查点在参照集上的得分。`retrospective_evaluation` 和 `not_deployable` 标明这些是用于绘制曲面的回顾性测量。

图中显示的五个准确率使用 `D/controls/` 中的扩展编码器，分别来自 `uniform.csv` 和 `mixed.csv` 中 `model_seed=0` 的行，以及 `placements_8449.csv` 中准确率最低的修复位置（并列时取最小的 `subset_seed`）。`placements_91.csv` 提供另一个混合策略的对照。`run_id`、`role`、`trial_seed`、`model_seed` 和 `subset_seed` 标识运行、对照组和随机抽样。`target_candidate_id` 和 `target_kappa` 标识所匹配的策略和剩余错误量。`oracle_*` 按单元格、记录或标签统计真值的访问与改动次数。`*_oov_repair_cells` 统计各编码器词表之外的改动。`test_correct / test_rows` 为测试准确率。`reference_acc` 为检查点得分，`mixed_reference_acc` 为混合策略的测试得分，`mixed_minus_gt` 为它与该修复位置的差，`comparison` 为比较结果。`reuse_completed_trial` 表示复用同一次抽样。以 `_sha256` 结尾的字段标识该次运行所用的掩码、表、编码器或实验方案。

`rebuild.sh` 写出 `figure01_space.csv`、`surface_interactions.csv`、`figure01_policies.csv`、`placement_comparisons.csv` 和 Beers 面板 `figure01_beers.csv`。表 16 使用 `E/e15` 中另外的重复实验。

### 附录 C.7：坐标筛选

在 `D/screening/` 中，`stage` 区分上下文评分与微调，`sample` 为分配的编号，`strategy` 表示统一策略锚点或采样得到的分配，`accuracy` 为其得分。`cell_purity` 和 `label_purity` 为加权的正确比例。`residual_error_mass` 覆盖特征，`residual_error_mass_all` 还包括标签。`witness_reach` 衡量有向见证的覆盖率。`sample_retention`、`variance_retention`、`ess_ratio` 和 `class_balance` 分别衡量保留的权重、相对特征方差、相对有效样本量和类别分布重合度。`retained_signal` 和 `prior_mass_retained` 记录保留的可约信号和先验总量。`harm_removed` 和 `harm_kept` 将含错记录的权重总量分为去除与保留两部分。`collateral` 和 `signal_kept` 对干净记录的权重总量做同样划分。

`analyses.sh` 由四个统一策略的坐标计算 `axes.csv`，由已评分的样本计算 `screening_pairs.csv`。`file`、`axis_x`、`axis_y` 和 `n` 为输入文件、坐标对和样本数。`admissible` 表示四个锚点互不相同。`r2` 为含交互项的二次拟合，`rho_x` 和 `rho_y` 为与准确率的 Spearman 相关系数。`screening_pairs_rank.csv` 给出各上下文配置下拟合的均值与最小值、文件数和联合可用性。`screening_counts.csv` 按坐标对给出总数。`paper_results/results_summary/` 中同名的两个文件是参考输出。

## 选择规则与运行分组

固定数据划分在 Adult 和 Flights 上使用种子 1，其余各表使用种子 0。`tools/select_runs.py` 选择参照准确率最高的运行，并列时取最小的训练种子。对四组配置，`tools/four_arms.py:best_row` 实现其余规则的固定次序。参照准确率相同时，先取固定规则（`e10_lr1e-05_full_k1`，TEP 上为 `e10_lr1e-05`），再依次取较少的轮数、较小的学习率、全参数优先于 LoRA、较少的估计器和较小的训练种子。两次搜索使用同一网格。表 18 在 `tools/summarize_runs.py` 中使用 10,000 次配对自助抽样，基础种子为 0。

- `e1` 在 `E` 下为多种子比较，在 `P` 下为动作集合比较。
- `e6` 在 `E` 下为参照集含错的运行，在 `P` 下为固定划分上的方法运行。
- F0 筛选质量状态的坐标，见 `posttrain/tabpfn_lane/f0_state_screening.py`。`paper_results/tools/f0_pairs.py` 对坐标对排序。
- F1 测量准确率随错误率的变化。
- F2 在相同划分上比较各准备方法，并训练下游模型。
- F3 测量对注入的依赖违反的检测召回率。
- F4 交替进行数据准备和训练（第 3.3 节，算法 3）。在 union 模式下，已保留的方案与新候选一起同 NoFix 比较，胜出者被保留。打乱对照会置换更新后的先验。
- F5 将 11 种流程与 CARVEPrep 比较（图 5）。Deletion only 独立运行选择，并保留该次运行中的删除。Evidence rule 不使用学习到的动作价值来构造逐记录候选。LoRA fit 训练 7,428,874 个参数中的 184,320 个。
- F6 在原始数据和准备后的数据上评估训练规则。
- F7 为每种动作集合下可用的候选方案打分。
- F8 运行附录 C.5 的传感器扩展（`f8ts`）和指令扩展（`f8text`）。

## 运行实验

`run_carveprep/run_experiment.sh` 的参数为驱动程序、数据集、方法和数据种子，列表用逗号分隔。F0 直接作为 Python 模块运行。`.txt` 运行清单的每一行格式为 `name|command`。请在仓库根目录运行第一个分隔符之后的命令。`main.txt` 和 `tabular.txt` 写出 `tabular_absorb.txt` 和 `consumers.txt` 所用的准备表。对六个传感器场景，先运行 `sensor_inputs.txt` 和 `tep_certified.txt`，再运行 `tep.txt` 中以 `e8_` 开头的条目。F8 的各单元使用 `TEP_RUN_DIR`（默认为 `results_and_logs/sensor_comparison`）。以 `e8b_` 开头的条目直接运行 21 个场景。`text.txt` 使用 Alpaca 数据池和 Qwen 检查点。训练命令使用所配置的模型权重和设备。详见[实验设置](OPTIONS_zh.md)和[对照方法的运行环境](BASELINES_zh.md)。

`paper_results/tools/summary.py` 生成中间表，`paper_results/tools/tables.py` 组装各面板。各图的绘制脚本是 `paper_results/figures/scripts/` 中的 `effects.py`、`gains.py`、`contrasts.py` 和 `studies.py`。它们的调用顺序和输出路径见 `paper_results/rebuild.sh`。

## 附录分析

`bash paper_results/analyses.sh` 还汇总附录 C.9 的对照实验。`E/e6z` 使用不含错误的参照集，`E/e6` 改变参照集的错误率，`E/e11b` 留出 40% 的参照记录用于自助法采纳。`E/e11` 在记录预算内使用认证采纳。`E/e12` 使用证据规则，`E/e16` 对外部修复使用两阶段采纳。

对于多种子的对照方法候选池，`E/e4` 包含每个数据集的五个种子。`E/e4b` 提供 Adult 种子 2、3 和 Tax 种子 2 的完整候选集，其中 BoostClean 删除的行以零权重表示。做这一比较时，请使用 `e4_baselines_only` 的行，每个数据集和数据种子取一组三次训练运行。表 3 使用 `E/e4` 中的固定数据划分。

`E/e9a_ms/e9a_raw.csv` 给出五个种子的迁移结果（`transfer_ms.csv`）。附录 C.9 中表 15 比较的测试记录区间使用 `E/e9a_e6/preds` 中的预测。TabICL 的运行使用 `E/e9b`、`E/e9b_ms1`、`E/e9b_ms2` 及各自的评估目录。附录 C.5 的指令评分检查使用 `E/e10/*/check.json`。
