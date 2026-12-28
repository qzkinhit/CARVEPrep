"""Parse experiment settings and write run records and prepared tables."""
from __future__ import annotations

import argparse
import os
import traceback

# Set thread and OpenMP defaults before importing model libraries.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import csv
import json
from pathlib import Path

from carveprep.config import CARVEPrepConfig, PriorBackend
from carveprep.models.tabpfn_v2 import TabPFNv2Adapter
from carveprep.utils.contracts import DatasetBlob
from tools.dataset_io import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results_and_logs" / "posttrain"
BACKENDS = ("lightgbm", "logreg", "tabpfn_v2")
DEVICES = ("cpu", "cuda", "mps")
CONSUMERS = ("support_set", "train_set")
BASE_FIELDS = ("dataset", "consumer", "error_type", "rho", "seed", "test_acc", "n_rows", "n_repaired",
               "n_deleted", "n_downweighted", "wall_seconds", "chosen_policy", "status", "error")


def add_common_args(parser: argparse.ArgumentParser, default_out: str) -> argparse.ArgumentParser:
    """Add arguments shared by the tabular experiments."""
    parser.add_argument("--datasets", nargs="*", default=["hospitals"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--rhos", nargs="*", type=float, default=[0.0, 0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--error_types", nargs="*", default=["mixture"])
    parser.add_argument("--max_rows", type=int, default=1000)
    parser.add_argument("--reference_rows", type=int, default=200)
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--backend", choices=BACKENDS, default="lightgbm")
    parser.add_argument("--consumers", nargs="*", choices=CONSUMERS, default=["train_set"])
    parser.add_argument("--finetune_epochs", type=int, default=CARVEPrepConfig.finetune_epochs)
    parser.add_argument("--cleaning_fraction", type=float, default=0.3)
    parser.add_argument("--action_rule", choices=["evidence", "value"], default=None,
                        help="evidence rule or learned action values (Section 3.2, Appendix D.2)")
    parser.add_argument("--batch_scale", type=float, default=1.0,
                        help="multiply the record cap by this factor, with a minimum of 20 rows")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--cfg", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override any CARVEPrepConfig field from the command line")
    parser.add_argument("--out", default=str(RESULTS_DIR / default_out))
    parser.add_argument("--artifacts_dir", default=None,
                        help="write each cell's prepared table and metadata under this directory")
    parser.add_argument("--spectrum_fractions", nargs="*", type=float, default=None,
                        help="cleaning-fraction grid of the candidate spectrum; clipped to the shared budget")
    parser.add_argument("--absorb", nargs="*", default=None, metavar="BASELINE",
                        help="run these baselines once per cell and absorb their prepared tables into the candidate spectrum")
    return parser


def parse_cfg_value(raw: str) -> object:
    """Parse a configuration value as a Boolean, integer, float or string."""
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


def cfg_overrides(args: argparse.Namespace) -> dict:
    """The ``--cfg key=value`` pairs as CARVEPrepConfig field values, empty when the flag is unused."""
    pairs = getattr(args, "cfg", None) or []
    return {item.split("=", 1)[0]: parse_cfg_value(item.split("=", 1)[1]) for item in pairs}


def scaled_rows(args: argparse.Namespace) -> int:
    """Return the record cap after applying ``--batch_scale``."""
    return max(20, int(args.max_rows * args.batch_scale))


def build_config(args: argparse.Namespace, seed: int, **overrides) -> CARVEPrepConfig:
    """Build a configuration from the command-line arguments and seed."""
    cfg = CARVEPrepConfig(prior_backend=PriorBackend(args.backend), device=args.device,
                     finetune_epochs=args.finetune_epochs, seed=seed,
                     cleaning_fractions=(args.cleaning_fraction,),
                     action_rule=getattr(args, "action_rule", None) or CARVEPrepConfig().action_rule)
    merged = {**overrides, **cfg_overrides(args)}
    return cfg.with_updates(**merged) if merged else cfg


def make_adapter(cfg: CARVEPrepConfig, task_type: str = "classification") -> TabPFNv2Adapter:
    """Construct the TabPFN-v2 adapter for the requested backend."""
    return TabPFNv2Adapter(device=cfg.device, n_estimators=cfg.finetune_n_estimators,
                           task_type=task_type)


def load_blob(name: str, args: argparse.Namespace, seed: int) -> DatasetBlob:
    """Load one dataset under the driver's row cap."""
    return load_dataset(name, max_rows=scaled_rows(args), seed=seed, data_root=args.data_root)


def failed_row(base: dict, exc: BaseException) -> dict:
    """Store the exception in the run record and optionally print its traceback."""
    if os.environ.get("CARVEPREP_TRACE"):
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    return {**base, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


class RowSink:
    """Append CSV records and index existing keys for resuming a run."""

    def __init__(self, path: str | Path, fieldnames: tuple[str, ...] | list[str],
                 key_fields: tuple[str, ...] | list[str],
                 report_fields: tuple[str, ...] | list[str] = ()) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self.key_fields = list(key_fields)
        self.report_fields = list(report_fields) or self.key_fields
        self.seen: set[tuple[str, ...]] = set()
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        if not is_new:
            with self.path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    self.seen.add(self.key(row))
        self._handle = self.path.open("a", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.fieldnames, extrasaction="ignore")
        if is_new:
            self._writer.writeheader()
            self._handle.flush()

    def key(self, row: dict) -> tuple[str, ...]:
        """The identity of a cell: the key columns as strings, in declaration order."""
        return tuple(str(row.get(field, "")) for field in self.key_fields)

    def has(self, **cell: object) -> bool:
        """Check whether the CSV contains the cell key."""
        return self.key(cell) in self.seen

    def write(self, row: dict) -> None:
        """Append and flush one row and print its summary."""
        self._writer.writerow({field: row.get(field, "") for field in self.fieldnames})
        self._handle.flush()
        self.seen.add(self.key(row))
        print(" ".join(f"{f}={row.get(f, '')}" for f in self.report_fields), flush=True)

    def close(self) -> None:
        """Close the csv handle."""
        self._handle.close()


class ArtifactSink:
    """Store each prepared table and its metadata under the corresponding run key."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def write_cell(self, row: dict, prepared, info: dict) -> Path:
        """Write the table and metadata and return their directory."""
        folder = (self.root / str(row.get("dataset", "?")) / f"rho{row.get('rho', '?')}"
                  / f"seed{row.get('seed', '?')}" / str(row.get("method", "?")))
        folder.mkdir(parents=True, exist_ok=True)
        train_df, labels, weights = prepared[0], prepared[1], prepared[2]
        out = train_df.copy()
        out["__label__"] = labels
        out["__sample_weight__"] = weights
        out.to_csv(folder / "train.csv", index=False)
        meta = {str(k): v for k, v in row.items()}
        for key, value in info.items():
            if str(key).startswith("_"):
                continue                       # Store these fields in separate files.
            try:
                json.dumps(value)
                meta[key] = value
            except (TypeError, ValueError):
                meta[key] = str(value)
        (folder / "info.json").write_text(json.dumps(meta, indent=2, default=str))
        records = info.get("_records")
        if records is not None:
            # Save allocation details in the row order of the prepared table.
            records.to_csv(folder / "records.csv", index=False)
        arrays = info.get("_adoption_arrays")
        if arrays:
            # Store per-record reference scores for replaying adoption.
            import numpy as np
            np.savez_compressed(folder / "adoption_trace.npz", **arrays)
        return folder
