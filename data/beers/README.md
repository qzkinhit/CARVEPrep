# beers

## Basic Information
- Records: 2,410 in the files, 2,406 after loading. The loader selects four data columns.
- Task: classification, label `style`, 3 feature columns
- Labels: `tools.dataset_io.load_dataset` drops four rows with missing clean labels. Of the 101 remaining styles, it keeps the nine most frequent clean styles and maps all others to `other` in both tables.
- Files: `dirty_index.csv`, `clean_index.csv` (row-aligned by the `index` column), `rules.txt`
- Sequential data: no
- Description: Craft beers classified by style from volume, alcohol content and bitterness.

The loader excludes brewery and location columns. No functional dependencies remain among the four selected columns.

## Column Definitions
| column | inferred type | role | distinct values | sentinel-missing cells | dirty cells |
|---|---|---|---|---|---|
| `style` | categorical | label | 102 | 4 | 2 |
| `ounces` | categorical | feature | 27 | 1 | 2409 |
| `abv` | categorical | feature | 80 | 62 | 692 |
| `ibu` | categorical | feature | 110 | 1004 | 0 |

## Error Statistics
The counts cover the four selected columns before loading (`dirty != clean` after string casting). Dropping the four rows removes four `ounces` differences. Both `style` differences disappear when the labels are grouped, leaving 3,097 differing cells.

| quantity | value |
|---|---|
| total cells | 9640 |
| dirty cells | 3103 |
| cell error rate | 0.3219 |
| dirty records | 2410 |
| record error rate | 1.0000 |
| columns carrying errors | 3 / 4 |
| most affected column | `ounces` (2409 cells) |

## Data Source
The indexed Beers pair from [UniClean](../../THIRD_PARTY_NOTICES.md) contains the source index and ten data columns. In rows 1052 and 1555 of this pair the fields after `beer_name` are shifted by one column, and both rows carry the label `other`.
