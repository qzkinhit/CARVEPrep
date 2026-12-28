# CARVEPrep

**Model-Aware Data Preparation for Tabular Foundation Model Post-Training** · ICLR 2027 · [中文](README_zh.md)

## Overview

A table with fewer errors does not always give a better tabular foundation model. CARVEPrep assigns one of four actions to each record: **retain, repair, delete or downweight**. It runs short post-training trials on the finalists and adopts the largest gain over the unchanged table (NoFix) that passes both the gain margin and the paired bootstrap test. If none passes, it keeps NoFix.

![Evidence, allocation and adoption](docs/figures/framework.png)

1. **Collect evidence.** CARVEPrep checks cells for errors and validates candidate replacements.
2. **Allocate actions.** It ranks records by evidence and assigns actions within the record budget.
3. **Compare tables.** In-context scores on the reference set help select the finalists. After adoption, the trained model's record losses update the priorities for the next round.

## Installation

Use Python 3.11 or 3.12. On macOS, install the OpenMP runtime for LightGBM first.

```bash
git clone https://github.com/qzkinhit/CARVEPrep.git
cd CARVEPrep
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest carveprep/tests -q -m "not slow"
```

## Quick start

Run the CPU example without model weights. It uses a logistic prior and an evidence-based allocation on Hospitals.

```bash
bash run.sh smoke
```

```python
from dataclasses import replace

from carveprep import CARVEPrep, CARVEPrepConfig
from carveprep.config import ConsumerEnd, PriorBackend
from tools.dataset_io import load_dataset

table = load_dataset("hospitals", max_rows=280, seed=0)
reference = table.clean.iloc[200:]          # verified records, separate from the working table
table = replace(table, dirty=table.dirty.iloc[:200], clean=None)
config = CARVEPrepConfig(action_rule="evidence", prior_backend=PriorBackend.LOGREG,
                         device="cpu", adoption_probe="proxy")
method = CARVEPrep(config)
result = method.allocate(table, reference_frame=reference)
training = method.execute(result, table, ConsumerEnd.TRAIN_SET)
print(result.chosen_policy, result.counts(), len(training.X))
```

## Reproduce tables and figures

```bash
bash paper_results/rebuild.sh
bash paper_results/analyses.sh
```

The first command rebuilds Tables 1–18, the data for Figure 1 and the plots in Figures 3–6. The second computes the appendix analyses. Both use the included records and write to `results_and_logs/paper/`. See the [exhibit index and run commands](docs/REPRODUCING.md) for inputs and the Figure 2 diagram.

## Repository layout

- `carveprep/` implements evidence, allocation, adoption and feedback.
- `benchmark/` and `posttrain/` contain [baselines](docs/BASELINES.md) and downstream experiments.
- `data/`, `tools/` and `run_carveprep/` provide the tabular and TEP data, loaders and [experiment settings](docs/OPTIONS.md). The [Alpaca loader](posttrain/llm_lane/text_data.py) reads a local dataset cache.
- `results/` and `paper_results/` contain run records, predictions and reproduction scripts.

## Citation

```bibtex
@inproceedings{qian2027carveprep,
  title     = {{CARVEPrep}: Model-Aware Data Preparation for Tabular Foundation Model Post-Training},
  author    = {Qian, Zekai and Ding, Xiaoou and Cheng, Haifeng and Zhou, Muyun and Wang, Chen and Wang, Hongzhi},
  booktitle = {The Fifteenth International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=b46UkkoZIT}
}
```

## License

The authors' code uses the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for datasets, external code and models.
