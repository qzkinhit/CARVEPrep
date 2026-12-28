# flights

## Basic Information
- Records: 2376, columns: 7 (index column dropped on load)
- Task: classification, label `arrival_delay_bucket`, 6 feature columns
- Files: `dirty_index.csv`, `clean_index.csv` (row-aligned by the `index` column), `rules.txt`
- Sequential data: no
- Description: Flight schedule/status records (flight->time FDs).

Functional dependencies loaded from `FALLBACK_FDS` in `tools/datasets_config.py`:
- `flight` -> `act_dep_time`
- `flight` -> `act_arr_time`
- `flight` -> `sched_dep_time`
- `flight` -> `sched_arr_time`

## Column Definitions
| column | inferred type | role | distinct values | sentinel-missing cells | dirty cells |
|---|---|---|---|---|---|
| `src` | categorical | feature | 38 | 0 | 0 |
| `flight` | categorical | feature | 100 | 0 | 0 |
| `sched_dep_time` | categorical | feature | 138 | 784 | 911 |
| `act_dep_time` | categorical | feature | 291 | 376 | 1558 |
| `sched_arr_time` | categorical | feature | 240 | 770 | 1100 |
| `act_arr_time` | categorical | feature | 329 | 382 | 1351 |
| `arrival_delay_bucket` | categorical | label | 3 | 0 | 0 |

## Error Statistics
Computed from the released clean-dirty pair (`dirty != clean` after string casting).

| quantity | value |
|---|---|
| total cells | 16632 |
| dirty cells | 4920 |
| cell error rate | 0.2958 |
| dirty records | 1904 |
| record error rate | 0.8013 |
| columns carrying errors | 4 / 7 |
| most affected column | `act_dep_time` (1558 cells) |

## Data Source
The indexed Flights pair from [UniClean](../../THIRD_PARTY_NOTICES.md) supplies the six input columns. Both files add `arrival_delay_bucket` as the prediction target.
