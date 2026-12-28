"""Method order and reference-selected cells for Tables 4, 9 and 10 and Figure 4."""
import csv
from pathlib import Path

TABULAR = ("adult", "beers", "breast_cancer", "flights", "hospitals", "tax")
SEQUENTIAL = ("tep", "tep/fault04", "tep/fault05", "tep/fault07", "tep/fault12", "tep/fault14")
DATASETS = TABULAR + SEQUENTIAL

# List methods in table column order.
GROUPS = (
    ("Uniform strategies", ("nofix", "repairall", "deleteall", "downweightall", "random_delete")),
    ("Cleaning", ("activeclean", "picket", "cleanlab", "prior_align", "raha_baran", "boostclean",
                  "jellyfish")),
    ("Selection", ("dsir", "el2n", "rho_loss", "influence", "dataoob", "herding", "grand")),
    ("Ablations", ("prior_only", "structural_only")),
    ("Ours", ("carveprep",)),
    ("Oracle", ("clean",)),
)
ORDER = [arm for _label, arms in GROUPS for arm in arms]
OURS = ("carveprep", "carveprep_topk")
ORACLE = "clean"
NO_REFERENCE = ("nofix", "repairall", "deleteall", "downweightall", "random_delete")
SCORED = ("ok", "degenerate")

# Split sizes, dependency counts and class counts for the default settings.
SPLITS = {"adult": (2000, 900, 500, 600, 1, 2), "beers": (2000, 900, 500, 600, 0, 10),
          "breast_cancer": (699, 294, 195, 210, 0, 2), "flights": (2000, 900, 500, 600, 4, 3),
          "hospitals": (1000, 420, 280, 300, 13, 5), "tax": (2000, 900, 500, 600, 3, 2),
          "tep": (960, 402, 268, 290, 0, 2), "tep/fault04": (960, 402, 268, 290, 0, 2),
          "tep/fault05": (960, 402, 268, 290, 0, 2), "tep/fault07": (960, 402, 268, 290, 0, 2),
          "tep/fault12": (960, 402, 268, 290, 0, 2), "tep/fault14": (960, 402, 268, 290, 0, 2)}

PRETTY = {"nofix": "NoFix", "repairall": "RepairAll", "deleteall": "DeleteAll",
          "downweightall": "DownweightAll", "random_delete": "RandomDelete",
          "activeclean": "ActiveClean", "picket": "Picket", "cleanlab": "Cleanlab",
          "prior_align": "PriorAlign", "raha_baran": "Raha+Baran", "boostclean": "BoostClean",
          "jellyfish": "Jellyfish", "dsir": "DSIR", "el2n": "EL2N", "rho_loss": "RHO-LOSS",
          "influence": "Ref. likelihood", "dataoob": "Data-OOB", "forgetting": "Forgetting",
          "herding": "Herding", "grand": "GraNd", "ref_loss_delete": "RefLossDelete",
          "dedup_only": "DedupOnly", "prior_only": "PriorOnly",
          "structural_only": "StructuralOnly", "carveprep": "CARVEPrep",
          "carveprep_topk": "CARVEPrep-topk", "carveprep_certified": "CARVEPrep-Cert", "clean": "Clean (oracle)",
          "arm_untouched": "Untouched", "arm_data": "Data only", "arm_model": "Model only", "arm_joint": "Both",
          "arm_interaction": "Interaction (pp)"}

def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("status") in SCORED]


def gt_records(method: str, dataset: str) -> int:
    """Count the clean records available to the method under the experiment protocol."""
    _records, training, reference, *_rest = SPLITS[dataset]
    if method == ORACLE:
        return training
    return 0 if method in NO_REFERENCE else reference


def load(root: Path, tabular: Path) -> tuple[dict, dict]:
    """Index results by dataset and method and collect each dataset's budget."""
    cells: dict[tuple[str, str], dict] = {}
    for path in (tabular, root / "f8ts_merged.csv"):
        for row in read_rows(path):
            if row["dataset"] in DATASETS:
                if (row["dataset"], row["method"]) in cells:
                    raise ValueError("Duplicate main comparison cell; aggregate explicitly before rendering")
                cells[(row["dataset"], row["method"])] = row
    sensor_rows = root.parent / "error_rate" / "validated" / "tep.csv"
    if sensor_rows.exists():
        sensor_data = read_rows(sensor_rows)
        assert len(sensor_data) == len(SEQUENTIAL)
        for row in sensor_data:
            assert row["dataset"] in SEQUENTIAL and row["method"] == "raha_baran" and row["status"] == "ok"
            cells[(row["dataset"], row["method"])] = row
    budgets = {}
    for dataset in DATASETS:
        acted = [float(cells[(dataset, m)].get("n_acted") or 0)
                 for m in ("dsir", "el2n", "cleanlab", "influence") if (dataset, m) in cells]
        budgets[dataset] = round(sum(acted) / len(acted)) if acted else 0
    return cells, budgets

