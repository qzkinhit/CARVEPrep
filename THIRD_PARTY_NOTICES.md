# Third-party notices

[中文](THIRD_PARTY_NOTICES_zh.md)

The [MIT license](LICENSE) applies to the authors' code. The following materials retain their source terms.

## Raha and Baran

[BigDaMa/raha](https://github.com/BigDaMa/raha) provides the error detection and correction package and the [synthetic Tax tables](https://github.com/BigDaMa/raha/tree/master/datasets/tax). Copyright 2019 Mohammad Mahdavi. [Apache License 2.0](https://github.com/BigDaMa/raha/blob/master/LICENSE.md) ([local copy](data/tax/LICENSE.pdf)). `data/tax/` and `data/tax10k/` contain the first 2,500 and 10,000 records, respectively, with a row index, standardized missing markers and numeric formatting.

- Mohammad Mahdavi, Ziawasch Abedjan, Raul Castro Fernandez, Samuel Madden, Mourad Ouzzani, Michael Stonebraker and Nan Tang. [Raha: A Configuration-Free Error Detection System](https://doi.org/10.1145/3299869.3324956). SIGMOD, 865–882, 2019.
- Mohammad Mahdavi and Ziawasch Abedjan. *Baran: Effective Error Correction via a Unified Context Representation and Transfer Learning*. PVLDB 13(11), 1948–1961, 2020.

## UniClean

The [UniClean benchmark](https://github.com/qzkinhit/Uniclean-bench-Result/tree/main/datasets_and_rules/original_datasets) distributes the indexed pairs in `1_hospital`, `2_flights` and `3_beers`. This release uses the clean `Condition` labels for Hospitals and adds `arrival_delay_bucket` to Flights. The source repository lists no separate redistribution license for the pairs. The authors give the following [citations](https://github.com/qzkinhit/Uniclean-bench-Result#citation):

- Xiaoou Ding, Zekai Qian, Hongzhi Wang, Siying Chen, Yafeng Tang, Hongbin Su, Huan Hu and Chen Wang. [UniClean: A Scalable Data Cleaning Solution for Mixed Errors based on Unified Cleaners and Optimized Cleaning Workflow](https://doi.org/10.14778/3749646.3749681). PVLDB 18(11), 4117–4130, 2025.
- Xiaoou Ding, Zekai Qian, Hongzhi Wang, Zhe Sun, Siying Chen, Hongbin Su and Huan Hu. [UniClean: A Multi-Signal Fusion Pipeline for Optimizing Data Cleaning Workflow](https://doi.org/10.1109/ICDE65448.2025.00362). ICDE, 4600–4603, 2025.

## Tennessee Eastman Process

`data/tep/` converts the [process test sequences](https://github.com/camaramm/tennessee-eastman-profBraatz) to CSV and adds an anomaly label. James J. Downs and Ernest F. Vogel developed the original process. Evan L. Russell, Leo H. Chiang and Richard D. Braatz developed the closed-loop modification at the Large Scale Systems Research Laboratory. Copyright 1998–2002 The Board of Trustees of the University of Illinois. [University of Illinois license and conditions](data/tep/LICENSE.txt).

- James J. Downs and Ernest F. Vogel. [A Plant-Wide Industrial Process Control Problem](https://doi.org/10.1016/0098-1354(93)80018-I). Computers & Chemical Engineering 17, 245–255, 1993. Presented at the AIChE Annual Meeting, 1990.
- Evan L. Russell, Leo H. Chiang and Richard D. Braatz. [Fault Detection in Industrial Processes Using Canonical Variate Analysis and Dynamic Principal Component Analysis](https://doi.org/10.1016/S0169-7439(00)00058-7). Chemometrics and Intelligent Laboratory Systems 51, 81–93, 2000.
- Leo H. Chiang, Evan L. Russell and Richard D. Braatz. [Fault Diagnosis in Chemical Processes Using Fisher Discriminant Analysis, Discriminant Partial Least Squares, and Principal Component Analysis](https://doi.org/10.1016/S0169-7439(99)00061-1). Chemometrics and Intelligent Laboratory Systems 50, 243–252, 2000.
- Evan L. Russell, Leo H. Chiang and Richard D. Braatz. [Data-driven Methods for Fault Detection and Diagnosis in Chemical Processes](https://doi.org/10.1007/978-1-4471-0409-4). Springer, 2000. Leo H. Chiang, Evan L. Russell and Richard D. Braatz. [Fault Detection and Diagnosis in Industrial Systems](https://doi.org/10.1007/978-1-4471-0347-9). Springer, 2001.

## UCI Machine Learning Repository

Both UCI sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Barry Becker and Ronny Kohavi. [Adult](https://archive.ics.uci.edu/dataset/2/adult). UCI, 1996. DOI: `10.24432/C5XW20`.
- William Wolberg. [Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original). UCI, 1990. DOI: `10.24432/C5HP4Z`.

`data/adult/` and `data/breast_cancer/` use indexed clean and corrupted pairs distributed by [REIN](https://github.com/mohamedyd/rein-benchmark). The repository lists no separate license for these pairs. Mohamed Abdelaal, Christian Hammacher and Harald Schöning. [REIN: A Comprehensive Benchmark Framework for Data Cleaning Methods in ML Pipelines](https://doi.org/10.48786/edbt.2023.43). EDBT, 499–511, 2023.

## Stanford Alpaca

`posttrain/llm_lane/text_data.py` loads the [Alpaca dataset](https://huggingface.co/datasets/tatsu-lab/alpaca) separately. The data card specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang and Tatsunori B. Hashimoto. [Stanford Alpaca: An Instruction-Following LLaMA Model](https://github.com/tatsu-lab/stanford_alpaca), 2023.

## Jellyfish

The Jellyfish baseline loads [NECOUDBFM/Jellyfish-7B](https://huggingface.co/NECOUDBFM/Jellyfish-7B) separately. The model card specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Haochen Zhang, Yuyang Dong, Chuan Xiao and Masafumi Oyamada. [Jellyfish: Instruction-Tuning Local Large Language Models for Data Preprocessing](https://aclanthology.org/2024.emnlp-main.497/). EMNLP, 8754–8782, 2024. DOI: `10.18653/v1/2024.emnlp-main.497`.

## Other code and models

- `benchmark/Methods/BoostClean/activedetect_root/` is a Python 3 port of [ActiveDetect](https://github.com/sjyk/activedetect), including BoostClean. Copyright 2016 Sanjay Krishnan. [MIT license](benchmark/Methods/BoostClean/activedetect_root/LICENSE.txt).
- `benchmark/Methods/selection/scorers.py` implements selection rules by Xie et al., Paul et al., Mindermann et al., Kwon and Zou, Welling, and Toneva et al. The local implementation uses the [MIT license](LICENSE).
- Separately loaded checkpoints follow their model cards: [TabPFN](https://huggingface.co/Prior-Labs/TabPFN-v2-clf), [TabICL](https://huggingface.co/jingang/TabICL), [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
