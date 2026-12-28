# hospitals

## Basic Information
- Records: 1000, columns: 19 (index column dropped on load)
- Task: classification, label `Condition`, 18 feature columns
- Files: `dirty_index.csv`, `clean_index.csv` (row-aligned by the `index` column), `rules.txt`
- Sequential data: no
- Description: Hospital quality measures by provider and condition.

Functional dependencies used by CARVEPrep (from `rules.txt`, filtered to loaded columns):
- `HospitalName` -> `PhoneNumber`
- `HospitalName` -> `ZipCode`
- `HospitalName` -> `ProviderNumber`
- `MeasureCode` -> `MeasureName`
- `MeasureCode` -> `Stateavg`
- `ProviderNumber` -> `HospitalName`
- `HospitalName` -> `Address1`
- `HospitalName` -> `HospitalOwner`
- `City` -> `CountyName`
- `ZipCode` -> `EmergencyService`
- `HospitalName` -> `City`
- `MeasureName` -> `MeasureCode`
- `HospitalName` -> `State`

## Column Definitions
| column | inferred type | role | distinct values | sentinel-missing cells | dirty cells |
|---|---|---|---|---|---|
| `ProviderNumber` | numeric | feature | 72 | 0 | 28 |
| `HospitalName` | categorical | feature | 69 | 0 | 24 |
| `Address1` | categorical | feature | 76 | 0 | 31 |
| `Address2` | categorical | feature | 1 | 1000 | 0 |
| `Address3` | categorical | feature | 1 | 1000 | 0 |
| `City` | categorical | feature | 72 | 0 | 33 |
| `State` | categorical | feature | 4 | 0 | 26 |
| `ZipCode` | numeric | feature | 71 | 0 | 30 |
| `CountyName` | categorical | feature | 65 | 0 | 39 |
| `PhoneNumber` | numeric | feature | 74 | 0 | 34 |
| `HospitalType` | categorical | feature | 13 | 0 | 32 |
| `HospitalOwner` | categorical | feature | 27 | 0 | 27 |
| `EmergencyService` | categorical | feature | 6 | 0 | 27 |
| `Condition` | categorical | label | 5 | 0 | 0 |
| `MeasureCode` | categorical | feature | 54 | 0 | 29 |
| `MeasureName` | categorical | feature | 64 | 0 | 36 |
| `Score` | categorical | feature | 69 | 167 | 23 |
| `Sample` | categorical | feature | 334 | 60 | 31 |
| `Stateavg` | categorical | feature | 74 | 0 | 27 |

## Error Statistics
Computed from the released clean-dirty pair (`dirty != clean` after string casting).

| quantity | value |
|---|---|
| total cells | 19000 |
| dirty cells | 477 |
| cell error rate | 0.0251 |
| dirty records | 388 |
| record error rate | 0.3880 |
| columns carrying errors | 16 / 19 |
| most affected column | `CountyName` (39 cells) |

## Data Source
The indexed Hospital pair from [UniClean](../../THIRD_PARTY_NOTICES.md) supplies the input columns. The dirty file uses the clean `Condition` target, replacing 32 corrupted label entries.
