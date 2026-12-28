# adult

## Basic Information
- Records: 45222, columns: 15 (index column dropped on load)
- Task: classification, label `income`, 14 feature columns
- Files: `dirty_index.csv`, `clean_index.csv` (row-aligned by the `index` column), `rules.txt`
- Sequential data: no
- Description: UCI Adult census income (education->educational_num FD).

Functional dependencies loaded from `FALLBACK_FDS` in `tools/datasets_config.py`:
- `education` -> `educational_num`

## Column Definitions
| column | inferred type | role | distinct values | sentinel-missing cells | dirty cells |
|---|---|---|---|---|---|
| `age` | numeric | feature | 74 | 0 | 0 |
| `workclass` | categorical | feature | 7 | 0 | 0 |
| `fnlwgt` | numeric | feature | 26741 | 0 | 0 |
| `education` | categorical | feature | 16 | 0 | 0 |
| `educational_num` | numeric | feature | 16 | 0 | 0 |
| `marital_status` | categorical | feature | 7 | 0 | 0 |
| `occupation` | categorical | feature | 14 | 0 | 0 |
| `relationship` | categorical | feature | 6 | 0 | 0 |
| `race` | categorical | feature | 5 | 0 | 0 |
| `gender` | categorical | feature | 2 | 0 | 0 |
| `capital_gain` | numeric | feature | 121 | 0 | 0 |
| `capital_loss` | numeric | feature | 97 | 0 | 0 |
| `hours_per_week` | numeric | feature | 96 | 0 | 0 |
| `native_country` | categorical | feature | 41 | 0 | 0 |
| `income` | numeric | label | 2 | 0 | 1701 |

## Error Statistics
Computed from the released clean-dirty pair (`dirty != clean` after string casting).

| quantity | value |
|---|---|
| total cells | 678330 |
| dirty cells | 1701 |
| cell error rate | 0.0025 |
| dirty records | 1701 |
| record error rate | 0.0376 |
| columns carrying errors | 1 / 15 |
| most affected column | `income` (1701 cells) |

## Data Source
The indexed pair comes from REIN (Abdelaal, Hammacher and Schöning, 2023), based on UCI Adult (Becker and Kohavi, 1996). See [sources and terms](../../THIRD_PARTY_NOTICES.md#uci-machine-learning-repository).
