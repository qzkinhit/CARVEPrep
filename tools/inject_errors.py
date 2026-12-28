"""Inject the requested error types into a copy of a clean table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from carveprep.detectors.error_injector import inject, inject_mixture
from tools.dataset_io import load_dataset


def main() -> None:
    """Inject errors into a clean table and write the corrupted copy."""
    parser = argparse.ArgumentParser(description="Inject controlled errors into a clean table.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="registry dataset name; its clean table is corrupted")
    source.add_argument("--input", help="csv to corrupt instead of a registry dataset")
    spec = parser.add_mutually_exclusive_group(required=True)
    spec.add_argument("--error_type", help="single error type, e.g. typo / fd_violation / missing")
    spec.add_argument("--mixture", help='json map of error type to rate, e.g. \'{"typo":0.05}\'')
    parser.add_argument("--rate", type=float, default=0.1, help="corruption rate for --error_type")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--target_col", default=None, help="restrict a single-type injection to one column")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--out", required=True, help="csv path for the corrupted table")
    parser.add_argument("--mask_out", default=None, help="optional .npy path for the injected-cell mask")
    args = parser.parse_args()

    if args.dataset:
        blob = load_dataset(args.dataset, max_rows=args.max_rows, data_root=args.data_root)
        assert blob.clean is not None, f"{args.dataset} has no clean table to corrupt"
        frame, fds, label = blob.clean, blob.fds, blob.label_column
    else:
        frame, fds, label = pd.read_csv(args.input, low_memory=False), [], None

    if args.mixture:
        dirty, mask = inject_mixture(frame, json.loads(args.mixture), seed=args.seed,
                                     fds=fds, label_column=label)
    else:
        dirty, mask = inject(frame, args.error_type, rate=args.rate, seed=args.seed,
                             fd=fds[0] if fds else None, target_col=args.target_col,
                             label_column=label)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dirty.to_csv(out, index=False)
    if args.mask_out:
        np.save(args.mask_out, mask)
    print(f"{out} rows={len(dirty)} injected_cells={int(np.asarray(mask).sum())} seed={args.seed}")


if __name__ == "__main__":
    main()
