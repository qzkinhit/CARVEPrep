# breast_cancer

## Basic Information
- Records: 699, columns: 10 (index column dropped on load)
- Task: classification, label `class`, 9 feature columns
- Files: `dirty_index.csv`, `clean_index.csv` (row-aligned by the `index` column), `rules.txt`
- Sequential data: no
- Description: Wisconsin breast cancer (numeric, statistical errors).

CARVEPrep loads no functional dependencies for this table.

## Column Definitions
| column | inferred type | role | distinct values | sentinel-missing cells | dirty cells |
|---|---|---|---|---|---|
| `Clump Thickness` | numeric | feature | 20 | 25 | 73 |
| `Uniformity of Cell Size` | numeric | feature | 16 | 23 | 699 |
| `Uniformity of Cell Shape` | numeric | feature | 16 | 24 | 699 |
| `Marginal Adhesion` | numeric | feature | 14 | 23 | 51 |
| `Single Epithelial Cell Size` | numeric | feature | 15 | 26 | 699 |
| `Bare Nuclei` | numeric | feature | 18 | 36 | 50 |
| `Bland Chromatin` | numeric | feature | 17 | 21 | 699 |
| `Normal Nucleoli` | numeric | feature | 16 | 25 | 63 |
| `Mitoses` | numeric | feature | 13 | 20 | 699 |
| `class` | numeric | label | 2 | 0 | 15 |

## Error Statistics
Computed from the released clean-dirty pair (`dirty != clean` after string casting).

| quantity | value |
|---|---|
| total cells | 6990 |
| dirty cells | 3747 |
| cell error rate | 0.5361 |
| dirty records | 699 |
| record error rate | 1.0000 |
| columns carrying errors | 10 / 10 |
| most affected column | `Uniformity of Cell Size` (699 cells) |

## Data Source
The indexed pair comes from REIN (Abdelaal, Hammacher and Schöning, 2023), based on UCI Breast Cancer Wisconsin (Original) (Wolberg, 1990). See [sources and terms](../../THIRD_PARTY_NOTICES.md#uci-machine-learning-repository).
