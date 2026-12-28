"""Mine functional dependencies from groups in the reference frame."""
from __future__ import annotations

import pandas as pd

from carveprep.config import CARVEPrepConfig
from carveprep.utils.numeric_canon import safe_to_numeric

KEY_SHARE = 0.5          # Maximum fraction of distinct values for a determinant.


def _categorical_columns(frame: pd.DataFrame) -> list[str]:
    """Select nonconstant columns below the numeric threshold."""
    out = []
    for col in frame.columns:
        series = frame[col]
        numeric = safe_to_numeric(series, errors="coerce")
        if int(numeric.notna().sum()) >= max(10, int(0.5 * len(series))):
            continue
        if series.astype(str).nunique() < 2:
            continue
        out.append(col)
    return out


def mine_dependencies(reference: pd.DataFrame, known: list[tuple[str, str]],
                      cfg: CARVEPrepConfig) -> list[tuple[str, str]]:
    """Ordered pairs A -> B of the reference frame that hold on nearly every witness-sized A-group."""
    assert len(reference) > 0, "dependencies are mined on a non-empty reference frame"
    frame = reference.astype(str)
    columns = _categorical_columns(frame)
    known_set = {(a, b) for a, b in known}
    n = len(frame)
    found: list[tuple[int, str, str]] = []
    for a in columns:
        if frame[a].nunique() > KEY_SHARE * n:
            continue
        sizes = frame.groupby(a).size()
        groups = sizes[sizes >= cfg.min_witness_group].index
        if len(groups) < cfg.mine_min_groups:
            continue
        part = frame[frame[a].isin(groups)]
        for b in columns:
            if b == a or (a, b) in known_set:
                continue
            purity = part.groupby(a)[b].nunique().eq(1)
            if purity.mean() >= cfg.mine_purity and int(purity.sum()) >= cfg.mine_min_groups:
                found.append((int(len(part)), a, b))
    found.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(a, b) for _, a, b in found[: cfg.mine_max_dependencies]]
