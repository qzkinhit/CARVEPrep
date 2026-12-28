# tep

## Basic Information
- Simulated process data: 21 fault sequences plus `normal.csv`
- Each sequence: 960 samples over 52 process variables (41 measured and 11 manipulated)
- Task: classification, label `anomaly`. Each fault sequence starts with 160 normal samples. The fault starts at sample 161.
- Sequential data: yes
- Load with `load_dataset("tep")` for the default record `fault01`, or `load_dataset("tep/faultNN")`

| record | rows | faulty rows | fault rate |
|---|---|---|---|
| `fault01` | 960 | 800 | 0.833 |
| `fault02` | 960 | 800 | 0.833 |
| `fault03` | 960 | 800 | 0.833 |
| `fault04` | 960 | 800 | 0.833 |
| `fault05` | 960 | 800 | 0.833 |
| `fault06` | 960 | 800 | 0.833 |
| `fault07` | 960 | 800 | 0.833 |
| `fault08` | 960 | 800 | 0.833 |
| `fault09` | 960 | 800 | 0.833 |
| `fault10` | 960 | 800 | 0.833 |
| `fault11` | 960 | 800 | 0.833 |
| `fault12` | 960 | 800 | 0.833 |
| `fault13` | 960 | 800 | 0.833 |
| `fault14` | 960 | 800 | 0.833 |
| `fault15` | 960 | 800 | 0.833 |
| `fault16` | 960 | 800 | 0.833 |
| `fault17` | 960 | 800 | 0.833 |
| `fault18` | 960 | 800 | 0.833 |
| `fault19` | 960 | 800 | 0.833 |
| `fault20` | 960 | 800 | 0.833 |
| `fault21` | 960 | 800 | 0.833 |

## Column Definitions
| column group | inferred type | role | note |
|---|---|---|---|
| `xmeas_1` .. `xmeas_41` | numeric | feature | measurements XMEAS(1–41) |
| `xmv_1` .. `xmv_11` | numeric | feature | manipulated variables XMV(1–11) |
| `anomaly` | binary | label | 1 after the fault is introduced |

The 52 features follow `anomaly` in source order. The normal sequence has label zero throughout.

## Error Statistics
The benchmark holds out the last 29 samples of each consecutive 96-sample block for testing. It injects errors into the training split.

## Data Source
The [Tennessee Eastman Process test sequences](https://github.com/camaramm/tennessee-eastman-profBraatz) use the process of Downs and Vogel (1993) and the closed-loop implementation of Russell, Chiang and Braatz (2000). See [source and license](../../THIRD_PARTY_NOTICES.md).
