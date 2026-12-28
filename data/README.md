# Datasets

`tools/datasets_config.py` defines dataset names, target columns, feature exclusions, and default records. Use `tools.dataset_io.load_dataset` to load a table or sequence.

| Group | Local layout | Evaluation |
|---|---|---|
| Tabular | `<name>/clean_index.csv`, `dirty_index.csv`, and `rules.txt` | Cell metrics compare the paired tables. Controlled experiments inject errors into a clean training split. |
| Tennessee Eastman | `tep/faultNN.csv` and `normal.csv` | Sequential fault classification |

The tabular registry includes Hospitals, Flights, Beers, Breast Cancer, Adult, and Tax, the six tables of the main paper comparison. The scale study also uses `tax10k`. The sequential experiments use the Tennessee Eastman fault scenarios. See [reproduction](../docs/REPRODUCING.md).

```python
from tools.dataset_io import load_dataset

blob = load_dataset("hospitals", max_rows=200, seed=0)
print(blob.shape)
```

The instruction pool is loaded separately by `posttrain/llm_lane/text_data.py`. See [third-party notices](../THIRD_PARTY_NOTICES.md) for attribution.
