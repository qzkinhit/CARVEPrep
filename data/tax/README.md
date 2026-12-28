# tax

## Basic Information
- Records: 2500, columns: 15 in the files, 12 after loading (`index`, `f_name`, `l_name` and `phone` are dropped)
- Task: classification, label `marital_status`, 11 feature columns
- Files: `dirty_index.csv`, `clean_index.csv` (row-aligned by the `index` column), `rules.txt`
- Sequential data: no
- Description: Synthetic tax records with dependencies from ZIP code to city and state and from area code to state.

Functional dependencies used by CARVEPrep (from `rules.txt`, filtered to loaded columns):
- `zip` -> `city`
- `zip` -> `state`
- `area_code` -> `state`

## Column Definitions
| column | inferred type | role | distinct values | sentinel-missing cells | dirty cells |
|---|---|---|---|---|---|
| `gender` | categorical | feature | 2 | 0 | 0 |
| `area_code` | numeric | feature | 267 | 0 | 0 |
| `city` | categorical | feature | 1834 | 0 | 1 |
| `state` | categorical | feature | 52 | 0 | 0 |
| `zip` | numeric | feature | 2357 | 0 | 0 |
| `marital_status` | categorical | label | 2 | 0 | 0 |
| `has_child` | categorical | feature | 2 | 0 | 7 |
| `salary` | numeric | feature | 20 | 0 | 0 |
| `rate` | numeric | feature | 259 | 3 | 1106 |
| `single_exemp` | numeric | feature | 28 | 0 | 0 |
| `married_exemp` | numeric | feature | 28 | 0 | 0 |
| `child_exemp` | numeric | feature | 26 | 0 | 0 |

## Error Statistics
Computed from the released clean-dirty pair (`dirty != clean` after string casting).

| quantity | value |
|---|---|
| total cells | 30000 |
| dirty cells | 1114 |
| cell error rate | 0.0371 |
| dirty records | 1107 |
| record error rate | 0.4428 |
| columns carrying errors | 3 / 12 |
| most affected column | `rate` (1106 cells) |

## Data Source
The [Raha Tax pair](../../THIRD_PARTY_NOTICES.md) contains 200,000 synthetic records. The main experiment samples from the first 2,500. The scale study uses the first 10,000 in `data/tax10k/`. Both pairs include a row index.
