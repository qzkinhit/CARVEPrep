# 实验设置

[English](OPTIONS.md)

命令行入口是 `run_carveprep/run_experiment.sh`。各驱动程序按需读取 `DEVICE`、`BACKEND`、`MAX_ROWS`、`REFERENCE_ROWS`、`RHO` 和 `OUT_DIR`。`SPECTRUM` 设置 F1、F2、F4、F6 和 F7 的清洗比例网格。`EXTRA` 传入驱动程序的其他参数。`--cfg` 只写一次，后面接以空格分隔的 `key=value` 项。默认值见 `carveprep/config/config.py`。[运行清单](../run_carveprep/queues/)不含[表 1 的三组标签](REPRODUCING_zh.md#表-1-与表-3)。

## 表格实验

F2 的驱动程序是 `posttrain/tabpfn_lane/f2_equal_budget_main.py`。表格数据的主比较使用 `RHO=0.4`，数据池上限为 2,000 条，参照记录最多 500 条，清洗比例从 0.05 到 0.30，步长 0.05。标准的 `f8ts` 只用 0.30 一个比例，上下文抽样不加权。参照集的划分与早停见附录 C.8。

| 设置 | 参数或配置 | 作用 |
|---|---|---|
| 训练重复 | `--train_seeds 0 1 2` | 在同一份准备表上训练三次。 |
| 输出 | `--extended_logging`、`--artifacts_dir DIR`、`--tag NAME` | 写出各阶段耗时、分类别指标、准备表、动作记录和分组标签。 |
| 参照集规模 | `--reference_subsample N` | 取按类别交错排列的嵌套子集。设为零时使用整个参照集。 |
| 参照集用途 | `--methods carveprep --append_reference` 或 `--methods ref_only nofix_plus_ref` | 第一条命令同时写出 `carveprep_plus_ref`。追加参照集的各组与 `ref_only` 用 `ref_fit` 训练，用 `ref_stop` 早停，后者由每个类别中每五条取一条的记录组成。 |
| 参照集错误 | `--reference_noise R` | 以比率 `R` 向参照集注入错误。 |
| 错误类型 | `--error_types`、`--inject_stats`、`--native_dirty` | 选择注入的错误类型，记录各类数量，或读取配对的脏表。`label_pairflip` 把标签翻转为与之配对的类别。 |
| 动作价值试验 | `--cfg value_inject_families=a+b` | 选择自监督试验所用的错误类型。 |
| 动作集合 | `--cfg action_menu=delete_only` | 可选 `full`、`delete_only`、`no_downweight` 或 `no_repair`。 |
| 候选集 | `--cfg candidate_pool=NAME` | `main` 使用共用候选。`existing_only` 去掉逐记录分配。`within_budget` 限制受影响的记录数。 |
| 缓存的准备表 | `--absorb_cached ROOT...`、`--absorb_cached_methods` | 读取各根目录下已对齐的 `train.csv`。`baselines_only` 将它们与 NoFix 组成候选，`baselines_grid` 另外改变选择比例，`union` 将它们并入主候选池。 |
| 外部修复 | `--absorb_cached ROOT --absorb_cached_methods jellyfish raha_baran --cfg candidate_pool=within_budget external_repair_sources=jellyfish+raha_baran external_repair_capped=true` | 根目录中需有已对齐的 NoFix、Jellyfish 和 Raha+Baran 表。删除与特征修复共用记录上限。 |
| 采纳 | `--cfg adoption_stage=icl_only` | 按上下文学习得分排序。`two_stage` 还会对入围候选做训练。`adoption_finalists` 设置入围数量，含 NoFix。 |
| 认证采纳 | `--cfg adoption_rule=certified acceptance_fraction=0.4 adopt_eps=0.0` | 用 60% 的参照记录构造 CARVEPrep 候选，用 40% 做投注检验。加入 Jellyfish 时使用 `--absorb jellyfish`，它采用完整参照集的列统计量，并保留标签。 |
| 反馈 | `MODE=union`、`ROUNDS=3`、`SPECTRUM=0.3` | 在 0.3 的记录上限下运行算法 3 的 F4 迭代。不设 `SPECTRUM` 时使用完整的比例网格。 |
| 训练规则网格 | `GRID=core` 或 `GRID=full` | 选择 `posttrain/tabpfn_lane/f6_joint.py` 中的 F6 网格。 |

## 其他输入与下游模型

- `posttrain/tabpfn_lane/eval_cached.py` 读取以 `--cell METHOD=PATH` 指定的 `train.csv` 准备表，输出准确率、平衡准确率和各类召回率。
- `posttrain/tabpfn_lane/gt_placement.py` 读取 `results/extended_experiments/placement_inputs/` 下的 `plan/`、`query/` 和 `truth/`。`placement.txt` 设置模型种子和修复位置分组。
- `tools/consumers/transfer_eval.py` 的参数为 `--roots`、`--consumers`、`--model_seeds` 和 `--out_dir`，输出 `transfer_raw.csv` 和 `preds/`。仓库中保存的迁移结果文件名为 `e9a_raw.csv`。`tools/consumers/tabicl_in_loop.py` 在数据准备过程中使用 TabICL。
- 在 Alpaca 上，`ref_loss_delete` 按给定指令和输入时基模型的回复损失从高到低删除记录。另一个对照 `carveprep_delonly` 在相同数据池和种子上只保留原分配中的删除。`posttrain/llm_lane/f8_text_equal_budget.py` 运行比较，`posttrain/llm_lane/text_value_probe_check.py` 为文本试验打分。
- `tools/adopted_actions.py` 从开启了结果保存的运行中读取各单元的 `records.csv`、`info.json` 和 `train.csv`。动作计数见 `results/extended_experiments/summaries/adopted_actions.csv`。
