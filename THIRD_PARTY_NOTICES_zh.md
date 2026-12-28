# 第三方声明

[English](THIRD_PARTY_NOTICES.md)

[MIT 许可](LICENSE)适用于作者代码。以下材料沿用其来源的条款。本页为中文说明，许可条款以英文原文为准。

## Raha 与 Baran

[BigDaMa/raha](https://github.com/BigDaMa/raha) 提供错误检测与修正软件包，以及[合成的 Tax 表](https://github.com/BigDaMa/raha/tree/master/datasets/tax)。Copyright 2019 Mohammad Mahdavi。许可为 [Apache License 2.0](https://github.com/BigDaMa/raha/blob/master/LICENSE.md)（[本地副本](data/tax/LICENSE.pdf)）。`data/tax/` 与 `data/tax10k/` 分别包含前 2,500 条和前 10,000 条记录，并添加了行索引，统一了缺失标记和数值格式。

- Mohammad Mahdavi, Ziawasch Abedjan, Raul Castro Fernandez, Samuel Madden, Mourad Ouzzani, Michael Stonebraker and Nan Tang. [Raha: A Configuration-Free Error Detection System](https://doi.org/10.1145/3299869.3324956). SIGMOD, 865–882, 2019.
- Mohammad Mahdavi and Ziawasch Abedjan. *Baran: Effective Error Correction via a Unified Context Representation and Transfer Learning*. PVLDB 13(11), 1948–1961, 2020.

## UniClean

[UniClean 基准](https://github.com/qzkinhit/Uniclean-bench-Result/tree/main/datasets_and_rules/original_datasets)发布了 `1_hospital`、`2_flights` 和 `3_beers` 中带索引的成对数据。本仓库在 Hospitals 上使用干净的 `Condition` 标签，并在 Flights 中添加了 `arrival_delay_bucket`。来源仓库没有为这些成对数据单独列出再分发许可。作者给出的[引用](https://github.com/qzkinhit/Uniclean-bench-Result#citation)如下。

- Xiaoou Ding, Zekai Qian, Hongzhi Wang, Siying Chen, Yafeng Tang, Hongbin Su, Huan Hu and Chen Wang. [UniClean: A Scalable Data Cleaning Solution for Mixed Errors based on Unified Cleaners and Optimized Cleaning Workflow](https://doi.org/10.14778/3749646.3749681). PVLDB 18(11), 4117–4130, 2025.
- Xiaoou Ding, Zekai Qian, Hongzhi Wang, Zhe Sun, Siying Chen, Hongbin Su and Huan Hu. [UniClean: A Multi-Signal Fusion Pipeline for Optimizing Data Cleaning Workflow](https://doi.org/10.1109/ICDE65448.2025.00362). ICDE, 4600–4603, 2025.

## 田纳西-伊斯曼过程

`data/tep/` 将[过程测试序列](https://github.com/camaramm/tennessee-eastman-profBraatz)转换为 CSV，并添加了异常标签。原始过程由 James J. Downs 和 Ernest F. Vogel 提出。闭环控制版本由 Evan L. Russell、Leo H. Chiang 和 Richard D. Braatz 在 Large Scale Systems Research Laboratory 开发。Copyright 1998–2002 The Board of Trustees of the University of Illinois。许可见 [University of Illinois 许可与条件](data/tep/LICENSE.txt)。

- James J. Downs and Ernest F. Vogel. [A Plant-Wide Industrial Process Control Problem](https://doi.org/10.1016/0098-1354(93)80018-I). Computers & Chemical Engineering 17, 245–255, 1993. 1990 年曾在 AIChE Annual Meeting 上报告。
- Evan L. Russell, Leo H. Chiang and Richard D. Braatz. [Fault Detection in Industrial Processes Using Canonical Variate Analysis and Dynamic Principal Component Analysis](https://doi.org/10.1016/S0169-7439(00)00058-7). Chemometrics and Intelligent Laboratory Systems 51, 81–93, 2000.
- Leo H. Chiang, Evan L. Russell and Richard D. Braatz. [Fault Diagnosis in Chemical Processes Using Fisher Discriminant Analysis, Discriminant Partial Least Squares, and Principal Component Analysis](https://doi.org/10.1016/S0169-7439(99)00061-1). Chemometrics and Intelligent Laboratory Systems 50, 243–252, 2000.
- Evan L. Russell, Leo H. Chiang and Richard D. Braatz. [Data-driven Methods for Fault Detection and Diagnosis in Chemical Processes](https://doi.org/10.1007/978-1-4471-0409-4). Springer, 2000. Leo H. Chiang, Evan L. Russell and Richard D. Braatz. [Fault Detection and Diagnosis in Industrial Systems](https://doi.org/10.1007/978-1-4471-0347-9). Springer, 2001.

## UCI 机器学习库

两个 UCI 数据来源均采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

- Barry Becker and Ronny Kohavi. [Adult](https://archive.ics.uci.edu/dataset/2/adult). UCI, 1996. DOI: `10.24432/C5XW20`.
- William Wolberg. [Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original). UCI, 1990. DOI: `10.24432/C5HP4Z`.

`data/adult/` 与 `data/breast_cancer/` 使用 [REIN](https://github.com/mohamedyd/rein-benchmark) 发布的带索引的干净表与含错表。该仓库没有为这些成对数据单独列出许可。引用为 Mohamed Abdelaal, Christian Hammacher and Harald Schöning. [REIN: A Comprehensive Benchmark Framework for Data Cleaning Methods in ML Pipelines](https://doi.org/10.48786/edbt.2023.43). EDBT, 499–511, 2023.

## Stanford Alpaca

`posttrain/llm_lane/text_data.py` 单独加载 [Alpaca 数据集](https://huggingface.co/datasets/tatsu-lab/alpaca)。数据卡注明的许可为 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。

Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang and Tatsunori B. Hashimoto. [Stanford Alpaca: An Instruction-Following LLaMA Model](https://github.com/tatsu-lab/stanford_alpaca), 2023.

## Jellyfish

对照方法 Jellyfish 单独加载 [NECOUDBFM/Jellyfish-7B](https://huggingface.co/NECOUDBFM/Jellyfish-7B)。模型卡注明的许可为 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。

Haochen Zhang, Yuyang Dong, Chuan Xiao and Masafumi Oyamada. [Jellyfish: Instruction-Tuning Local Large Language Models for Data Preprocessing](https://aclanthology.org/2024.emnlp-main.497/). EMNLP, 8754–8782, 2024. DOI: `10.18653/v1/2024.emnlp-main.497`.

## 其他代码与模型

- `benchmark/Methods/BoostClean/activedetect_root/` 是 [ActiveDetect](https://github.com/sjyk/activedetect) 的 Python 3 移植版，其中包含 BoostClean。Copyright 2016 Sanjay Krishnan。许可为 [MIT 许可](benchmark/Methods/BoostClean/activedetect_root/LICENSE.txt)。
- `benchmark/Methods/selection/scorers.py` 实现了 Xie 等、Paul 等、Mindermann 等、Kwon 与 Zou、Welling 以及 Toneva 等提出的选择规则。本地实现采用 [MIT 许可](LICENSE)。
- 单独加载的检查点遵循各自的模型卡，包括 [TabPFN](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)、[TabICL](https://huggingface.co/jingang/TabICL) 和 [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。
