"""Return the Jellyfish repairs, cell mask and inference statistics."""
from __future__ import annotations

import pandas as pd

from benchmark.Methods.Jellyfish.jellyfish import jellyfish


def clean(dirty: pd.DataFrame, fds: list[tuple[str, str]], blob_meta,
          reference_frame: pd.DataFrame | None = None,
          budget_fraction: float | None = None, seed: int = 0) -> dict:
    """Detect with Jellyfish ED and repair with Jellyfish DI."""
    assert reference_frame is not None, "Jellyfish prescreen and knowledge injection need the shared reference frame"
    repaired, flagged, report = jellyfish(dirty, reference_frame, blob_meta.name, fds,
                                          blob_meta.label_column)
    return {"repaired": repaired, "sample_weight": None, "flagged": flagged,
            "note": "Jellyfish-7B error detection and imputation",
            **report}
