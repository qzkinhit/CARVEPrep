# 对照方法与统一策略

[English](BASELINES.md)

表 1、4、9、10、18 使用 `posttrain/tabpfn_lane/f2_equal_budget_main.py` 中的 F2 接口。数据划分和数据准备的接口约定见 `posttrain/tabpfn_lane/common.py`。每次数据准备返回一张表、对应的标签和样本权重，权重为零的记录不参与训练。干净参照集与测试集互不重叠（附录 C.8）。

下面各表中的路径相对于 `benchmark/Methods/`。`posttrain/tabpfn_lane/baselines.py` 给出方法键与入口函数的对应关系。F2 把清洗比例（主设置为 0.30）传给各方法的包装程序。有记录上限的方法在规模为 `n` 的数据池中最多处理 `ceil(0.30 n)` 条记录。`run_carveprep/queues/` 中的运行清单不含[表 1 中以对比 CSV 提供的三组标签](REPRODUCING_zh.md#表-1-与表-3)。最后一列的“无”表示该方法不使用自然语言提示词。

Jellyfish 默认在本地运行。如需在远程 GPU 主机上运行，请将 `JELLYFISH_HOST` 和 `JELLYFISH_REMOTE_ROOT` 设为主机名和工作目录。工作进程接收脏表、参照记录、依赖和列元数据。`JELLYFISH_GPU`、`JELLYFISH_PYTHON`、`JELLYFISH_HF_HOME` 和 `JELLYFISH_REPO` 分别指定设备、解释器、模型缓存和 Python 导入路径。

## 清洗

原始的 [Picket 方法](https://doi.org/10.1007/s00778-021-00699-w)（Liu、Zhou 和 Rekatsinas，2022）按重建损失过滤训练记录。这里的实现对单个单元格做重建和修复，并保留所有行。

CARVEPrep-Cert 用 60% 的参照记录构造自身候选，其余 40% 用于投注检验。它的外部 Jellyfish 候选使用完整参照集的列统计量，与单独运行的 Jellyfish 相同。Jellyfish 不改动标签列。

| 方法 | 实现 | 输入与操作 | 主要设置 | 提示词 |
|---|---|---|---|---|
| ActiveClean | `ActiveClean/activeclean.py`、`ActiveClean/activeclean_wrapper.py` | 输入脏特征与标签、依赖和带标签的参照样本。按梯度长度采样，返回重要性权重。 | F2 使用记录预算，`oracle_aligned=False`。单独运行时默认调用 20 次，每批 5 条，SGD 对数损失，`max_iter=5`。 | 无 |
| Picket | `Picket/picket.py` | 用其余脏列嵌入之和重建每个被遮蔽的列，替换重建损失高的单元格。 | 宽度 48，两层线性层加 ReLU，30 轮，Adam 学习率 0.005，类别数上限 200，阈值为该列正损失中位数的 8 倍。 | 无 |
| Cleanlab | `Cleanlab/cleanlab.py`、`Cleanlab/cleanlab_wrapper.py` | 输入脏特征与标签。按自置信度对标签问题排序，再按置信度从低到高填满剔除预算。 | 逻辑回归迭代 300 次，最多 5 折。不足 5 条记录的类别会合并。安装了 `cleanlab` 时，初始排序由 `cleanlab.filter.find_label_issues` 给出。实验环境中 `cleanlab` 的版本为 2.9.0。 | 无 |
| PriorAlign | `PriorAlign/prioralign.py`、`PriorAlign/prior_align_wrapper.py` | 比较脏表与参照集的特征分布。以降低平均 Jensen–Shannon 散度为目标，贪心地选择填补、截断、去重或规范化。 | `OBJECTIVE=prior`，最多 3 步，鲁棒 z 阈值 4，MAD 缩放系数 1.4826。 | 无 |
| Raha+Baran | `RahaBaran/raha_baran.py`、`RahaBaran/raha_worker.py` | Raha 检测错误，Baran 修正错误。`build_frame_labeler` 用参照集的值域、取值范围和依赖多数值标注抽到的脏元组。 | 每个阶段标注 20 次，由 `RAHA_LABELING_BUDGET` 设置。`RAHA_VENV` 指定装有 `raha` 的环境。 | 无 |
| BoostClean | `BoostClean/boostclean.py`、`BoostClean/boostclean_worker.py` | 用脏特征及其标签，按验证准确率评估检测器与修复方法的组合。返回 ActiveDetect 修复后的训练行。 | 5 轮提升，随机森林含 10 棵树，种子为 0。`RAHA_VENV` 指定工作进程的解释器。 | 无 |
| Jellyfish | `Jellyfish/jellyfish.py`、`Jellyfish/jellyfish_worker.py` | 使用序列化的脏行、参照统计量和依赖映射。先筛选单元格，再检测错误，最后填补标出的值。 | `NECOUDBFM/Jellyfish-7B`，批大小 16，贪心解码，检测生成 4 个词元，填补生成 24 个词元。为控制推理时间，每张表最多有 1,200 个筛出的单元格送入模型，优先顺序为缺失值、依赖违反、参照值域之外的值、参照取值范围之外的值，同类单元格按记录顺序排列。其余筛出的单元格采用依赖映射或参照集的列众数，除 Beers 和 Breast Cancer 外，主比较中改动的单元格大多来自这一步。工作进程的选项 `--max-ed` 设置该上限。使用本地检查点时设置 `JELLYFISH_MODEL`。 | `Jellyfish/jellyfish_worker.py` 中的 `ed_prompt`、`di_prompt` 和 `column_knowledge` |

## 选择

表 3 第三行的扩展候选池在 0.05、0.10、0.15、0.20、0.25 和 0.30 六个删除比例下应用八种规则，即七种选择类对照方法（DSIR、EL2N、RHO-LOSS、参照似然、Data-OOB、herding 和 GraNd）加上遗忘计数。`posttrain/tabpfn_lane/common.py` 的 `GRID_SELECTION` 用 `influence` 表示参照似然。

`selection/selection.py` 用共享词表编码特征和标签，以训练池的统计量标准化特征，再按得分从高到低稳定排序，保留前 `max(1, round(0.70 n))` 条记录。数据池上的探测模型使用分层三折逻辑回归（`max_iter=300`），类别过小时改为在整个数据池上拟合。每一行给出 `selection/scorers.py` 中对应的函数名。

| 方法 | 实现 | 输入与得分 | 主要设置 | 提示词 |
|---|---|---|---|---|
| DSIR | `selection/scorers.py:score_dsir` | 输入数据池与参照记录的序列化特征。以两者词元分布的对数比为得分，用 Gumbel top-k 采样。 | 一元与二元词组，4,096 个桶，加一平滑，使用运行种子。 | 无 |
| EL2N | `selection/scorers.py:score_el2n` | 使用探测模型的概率与观测标签。保留与独热标签的欧氏误差较大的记录。 | 三折探测模型，保留 70%。 | 无 |
| RHO-LOSS | `selection/scorers.py:score_rho_loss` | 输入数据池的特征、标签和带标签的参照集。用探测模型的损失减去参照模型的负对数似然。 | 三折探测模型，参照逻辑回归迭代 300 次，保留 70%。 | 无 |
| 参照似然（`influence`） | `selection/scorers.py:score_influence` | 拟合参照模型，按观测标签的对数概率对脏记录排序。 | 参照逻辑回归迭代 300 次，保留 70%。 | 无 |
| Data-OOB | `selection/scorers.py:score_dataoob` | 输入脏特征与标签。以袋外预测的正确比例估计每条记录的价值。 | 50 个大小为 `n` 的自助样本，逻辑回归迭代 300 次，保留 70%。 | 无 |
| Herding | `selection/scorers.py:score_herding` | 输入标准化后的数据池特征。逐条选取记录，使已选记录的特征均值逼近数据池均值。 | 欧氏均值匹配，保留 70%。 | 无 |
| GraNd | `selection/scorers.py:score_grand` | 使用探测模型的概率、特征与标签。得分为预测误差范数与特征范数之积的相反数。 | 三折探测模型，L2 范数，保留 70%。 | 无 |

## 统一策略

F2 的入口是 `posttrain/tabpfn_lane/common.py` 中对应的 `run_*` 函数。`carveprep/config/config.py` 设置证据与权重的默认值。`carveprep/core/adoption/candidate_policies.py` 实现共用的修复与删除操作。

| 策略 | 实现与 F2 入口 | 输入与操作 | 主要设置 | 提示词 |
|---|---|---|---|---|
| NoFix | `DoNothing/donothing.py`、`run_nofix` | 脏表和观测标签原样进入训练。 | 所有记录权重为 1。 | 无 |
| RepairAll | `RepairAll/repairall.py`、`run_repairall` | 根据脏表和依赖，写入所有通过结构检查的候选值。 | 单元格先验为零，见证组至少 3 条，支持率 0.60，领先幅度 0.15。 | 无 |
| DeleteAll | `DeleteAll/deleteall.py`、`run_deleteall` | 根据脏表和依赖，标出含有结构可疑单元格的记录。 | 标出的记录权重为 0，其余为 1。 | 无 |
| DownweightAll | `DownweightAll/downweightall.py`、`run_downweightall` | 与 DeleteAll 使用同一组结构可疑记录。 | 标出的记录权重为 `min_weight=0.25`，其余为 1。 | 无 |
| RandomDelete | `RandomDelete/randomdelete.py`、`run_random_delete` | 从脏数据池中均匀抽取行。 | 无放回抽样，使用运行种子，`ceil(0.30 n)` 条记录权重为零。 | 无 |
| StructuralOnly | `run_structural_only` | 按依赖得分加重复记录加分对记录排序，在预算内应用经验证的依赖修复。 | 选中的记录若有至少两个未解决单元格的得分达到 0.5，则删除。 | 无 |
