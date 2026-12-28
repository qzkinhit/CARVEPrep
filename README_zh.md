# CARVEPrep

**面向表格基础模型后训练的模型感知数据准备** · ICLR 2027 · [English](README.md)

## 总览

表中的错误更少，训练出的表格基础模型却不一定更好。CARVEPrep 为脏表中的每条记录分配一种动作：**保留、修复、删除或降权**。它对入围的候选表做短程后训练，在相对原表（NoFix）的增益超过门槛且通过配对自助法检验的候选中，采纳平均增益最大的一个。若无候选通过，则保留原表。

![证据、动作分配与采纳](docs/figures/framework_zh.png)

1. **收集证据。** CARVEPrep 检测单元格中的错误并验证候选修复值。
2. **分配动作。** 根据证据对记录排序，在记录预算内分配动作。
3. **比较候选表。** 根据参照集上的上下文学习得分筛选候选表。采纳后，用训练好的模型在各条记录上的损失更新下一轮的优先级。

## 安装

使用 Python 3.11 或 3.12。macOS 上请先安装 LightGBM 所需的 OpenMP 运行库。

```bash
git clone https://github.com/qzkinhit/CARVEPrep.git
cd CARVEPrep
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest carveprep/tests -q -m "not slow"
```

## 快速开始

这个 CPU 示例在 Hospitals 上使用逻辑回归先验和基于证据的动作分配，无需下载模型权重。

```bash
bash run.sh smoke
```

```python
from dataclasses import replace

from carveprep import CARVEPrep, CARVEPrepConfig
from carveprep.config import ConsumerEnd, PriorBackend
from tools.dataset_io import load_dataset

table = load_dataset("hospitals", max_rows=280, seed=0)
reference = table.clean.iloc[200:]          # 已核验的记录，与工作表不重叠
table = replace(table, dirty=table.dirty.iloc[:200], clean=None)
config = CARVEPrepConfig(action_rule="evidence", prior_backend=PriorBackend.LOGREG,
                         device="cpu", adoption_probe="proxy")
method = CARVEPrep(config)
result = method.allocate(table, reference_frame=reference)
training = method.execute(result, table, ConsumerEnd.TRAIN_SET)
print(result.chosen_policy, result.counts(), len(training.X))
```

## 复现表图

```bash
bash paper_results/rebuild.sh
bash paper_results/analyses.sh
```

第一条命令从仓库记录生成表 1–18 和图 1 的数据，重绘图 3–6。第二条命令计算附录分析。结果写入 `results_and_logs/paper/`。详见[表图索引、图 2 原图与实验命令](docs/REPRODUCING_zh.md)。

## 目录结构

- `carveprep/`：证据、动作分配、采纳与反馈。
- `benchmark/`、`posttrain/`：[对照方法](docs/BASELINES_zh.md)和下游实验。
- `data/`、`tools/`、`run_carveprep/`：表格和 TEP 数据、加载工具与[实验设置](docs/OPTIONS_zh.md)。[Alpaca 加载器](posttrain/llm_lane/text_data.py)从本地缓存读取数据。
- `results/`、`paper_results/`：逐次记录、预测与复现脚本。

## 引用

```bibtex
@inproceedings{qian2027carveprep,
  title     = {{CARVEPrep}: Model-Aware Data Preparation for Tabular Foundation Model Post-Training},
  author    = {Qian, Zekai and Ding, Xiaoou and Cheng, Haifeng and Zhou, Muyun and Wang, Chen and Wang, Hongzhi},
  booktitle = {The Fifteenth International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=b46UkkoZIT}
}
```

## 许可

作者代码采用 [MIT 许可](LICENSE)。数据、外部代码与模型的条款见[第三方声明](THIRD_PARTY_NOTICES_zh.md)。
