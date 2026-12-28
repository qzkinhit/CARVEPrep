"""Combine cell-level error indicators, repair candidates and validation masks."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from carveprep.config.config import ErrorType, EvidenceTier, CARVEPrepConfig
from carveprep.core.evidence.witness import mask_fd_on_suspect_lhs, tier_value, witness_tiers
from carveprep.core.signals.structural_evidence import structural_evidence
from carveprep.utils.contracts import EvidenceMatrices
from carveprep.utils.numeric_canon import dominant_template_share, format_template, lossless_numeral, safe_to_numeric
from carveprep.utils.robust_stats import despike_series, mad_z
from carveprep.utils.sentinels import is_sentinel

MIN_COLUMN_VALUES = 8        # Minimum observed values required for a column check.
NUMERIC_COLUMN_SHARE = 0.5   # Minimum numeric share for format and outlier checks.
SPIKE_TIER_SCALE = 8.0       # robust z is mapped to the in-tier strength by z / this, capped at 1

_TRAILING_ZERO_DECIMALS = re.compile(r"\.0+$")   # Remove an all-zero fractional part.
_FORMAT_SYMBOLS = re.compile(r"[\s,_'$€£¥%]")    # Separators, currency symbols and percent signs allowed in numeric conversions.


def edit_distance_within(left: str, right: str, max_distance: int) -> bool:
    """True when the Levenshtein distance between two strings is at most ``max_distance``."""
    if abs(len(left) - len(right)) > max_distance:
        return False
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + int(a != b)))
        if min(current) > max_distance:
            return False
        previous = current
    return previous[-1] <= max_distance


def alphanumeric_content(value: str) -> str:
    """Normalize case and discard formatting while preserving digits, letters, signs and decimal points."""
    text = str(value).strip().lower()
    if "." in text:
        stripped = re.sub(r"(\.\d*?)0+$", r"\1", text)
        if stripped != text:
            text = re.sub(r"\.$", "", stripped)
    return "".join(ch for ch in text if ch.isalnum() or ch in ".-+")


def content_preserving(cell: str, candidate_value: str) -> bool:
    """Check that the observed and proposed values have the same normalized content."""
    return alphanumeric_content(cell) == alphanumeric_content(candidate_value)


def format_candidate(cell: str) -> str | None:
    """Extract a bare numeral after removing formatting symbols."""
    text = str(cell).strip()
    stripped = _FORMAT_SYMBOLS.sub("", text)
    canonical = lossless_numeral(stripped)
    if canonical is None:
        canonical = stripped
    return None if canonical == text else canonical


def format_channel(df: pd.DataFrame, cfg: CARVEPrepConfig, tier: np.ndarray, candidate: np.ndarray,
                   gate_passed: np.ndarray, error_type: np.ndarray) -> None:
    """Rewrite content-preserving numerals in columns whose convention is a bare numeral."""
    for j, col in enumerate(df.columns):
        values = df[col].astype(str).str.strip().to_numpy(dtype=object)
        observed = np.array([not is_sentinel(v) for v in values], dtype=bool)
        if int(observed.sum()) < MIN_COLUMN_VALUES:
            continue
        template, share = dominant_template_share(df[col])
        if template != "n" or share < cfg.dominant_share:
            continue   # Skip columns without a dominant numeral format.
        for r in np.flatnonzero(observed & ~gate_passed[:, j]):
            cell = values[r]
            canonical = format_candidate(cell)
            if canonical is not None and content_preserving(cell, canonical):
                candidate[r, j], gate_passed[r, j] = canonical, True
                if error_type[r, j] == ErrorType.NONE:
                    error_type[r, j] = ErrorType.FORMAT
                tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.DIRECTED_WITNESS, share))
            elif format_template(cell) != template:
                # Flag inconsistent formats without proposing a value.
                if error_type[r, j] == ErrorType.NONE:
                    error_type[r, j] = ErrorType.FORMAT
                tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.UNDIRECTED_WITNESS, share))


# Strip a rare prefix when the remaining string matches a frequent column format.
PREFIX_RARE_SHARE = 0.05     # Upper frequency limit for the original format.
PREFIX_FREQUENT_SHARE = 0.15  # Minimum frequency for the suffix format.


def template_shares(values: np.ndarray) -> dict[str, float]:
    """Share of each shape among the observed cells of a column."""
    observed = [v for v in values if not is_sentinel(v)]
    if not observed:
        return {}
    counts: dict[str, int] = {}
    for value in observed:
        counts[format_template(value)] = counts.get(format_template(value), 0) + 1
    return {shape: count / len(observed) for shape, count in counts.items()}


def prefix_stripped_candidate(cell: str, shares: dict[str, float]) -> str | None:
    """Suffix of a rare-shaped cell whose own shape is frequent in the column, else None."""
    text = str(cell).strip()
    if shares.get(format_template(text), 0.0) >= PREFIX_RARE_SHARE:
        return None
    parts = text.split()
    for start in range(1, len(parts)):
        tail = " ".join(parts[start:])
        if shares.get(format_template(tail), 0.0) >= PREFIX_FREQUENT_SHARE:
            return tail
    return None


def prefix_channel(df: pd.DataFrame, cfg: CARVEPrepConfig, tier: np.ndarray, candidate: np.ndarray,
                   gate_passed: np.ndarray, error_type: np.ndarray) -> None:
    """Remove leading tokens when the suffix matches a frequent format."""
    for j, col in enumerate(df.columns):
        values = df[col].astype(str).str.strip().to_numpy(dtype=object)
        observed = np.array([not is_sentinel(v) for v in values], dtype=bool)
        if int(observed.sum()) < MIN_COLUMN_VALUES:
            continue
        shares = template_shares(values)
        if not shares:
            continue
        for r in np.flatnonzero(observed & ~gate_passed[:, j]):
            tail = prefix_stripped_candidate(values[r], shares)
            if tail is None:
                continue
            candidate[r, j], gate_passed[r, j] = tail, True
            if error_type[r, j] == ErrorType.NONE:
                error_type[r, j] = ErrorType.FORMAT
            tier[r, j] = max(tier[r, j],
                             tier_value(EvidenceTier.DIRECTED_WITNESS,
                                        shares.get(format_template(tail), 0.0)))


def typo_channel(df: pd.DataFrame, cfg: CARVEPrepConfig, tier: np.ndarray, candidate: np.ndarray,
                 gate_passed: np.ndarray, error_type: np.ndarray) -> None:
    """Match each rare spelling to a unique frequent neighbor within the edit threshold."""
    n_rows = max(len(df), 1)
    for j, col in enumerate(df.columns):
        values = df[col].astype(str).str.strip()
        observed = values[~values.map(is_sentinel)]
        if len(observed) < MIN_COLUMN_VALUES:
            continue
        # Count every observed cell in the denominator of the numeric share.
        numeric_share = safe_to_numeric(observed, errors="coerce").notna().sum() / max(len(observed), 1)
        if float(numeric_share) >= NUMERIC_COLUMN_SHARE:
            continue   # Handle numeric columns in the format and outlier checks.
        counts = observed.value_counts()
        if float(counts.size) / float(n_rows) > cfg.typo_max_cardinality:
            continue   # Skip high-cardinality columns.
        total = float(counts.sum())
        frequent = [str(v) for v, c in counts.items() if c >= cfg.typo_min_count]
        rare = [str(v) for v, c in counts.items() if c < cfg.typo_min_count]
        if not frequent or not rare:
            continue
        neighbour: dict[str, str] = {}
        for value in rare:
            near = [f for f in frequent if edit_distance_within(value, f, cfg.typo_max_edit_distance)]
            if len(near) == 1:
                neighbour[value] = near[0]   # Require one frequent neighbor.
        if not neighbour:
            continue
        cells = values.to_numpy(dtype=object)
        for r in np.flatnonzero(~gate_passed[:, j]):
            source = str(cells[r])
            target = neighbour.get(source)
            if target is None:
                continue
            if float(counts[target]) < cfg.typo_count_ratio * float(counts[source]):
                continue   # Skip pairs below the frequency ratio threshold.
            candidate[r, j], gate_passed[r, j] = target, True
            if error_type[r, j] == ErrorType.NONE:
                error_type[r, j] = ErrorType.TYPO
            tier[r, j] = max(tier[r, j],
                             tier_value(EvidenceTier.DIRECTED_WITNESS, float(counts[target]) / total))


def spike_channel(df: pd.DataFrame, cfg: CARVEPrepConfig, tier: np.ndarray, candidate: np.ndarray,
                  gate_passed: np.ndarray, error_type: np.ndarray) -> None:
    """Propose interpolated replacements for sensor spikes."""
    for j, col in enumerate(df.columns):
        numeric = safe_to_numeric(df[col], errors="coerce")
        if int(numeric.notna().sum()) < cfg.min_ts_points:
            continue
        filled, spike = despike_series(df[col], cfg.robust_z, cfg.mad_scale, cfg.min_ts_points)
        if not spike.any():
            continue
        z = mad_z(numeric.to_numpy(dtype=float), cfg.mad_scale)
        replacement = filled.to_numpy(dtype=float)
        for r in np.flatnonzero(spike & ~gate_passed[:, j]):
            candidate[r, j], gate_passed[r, j] = float(replacement[r]), True
            if error_type[r, j] == ErrorType.NONE:
                error_type[r, j] = ErrorType.SPIKE
            tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.UNDIRECTED_WITNESS,
                                                    min(z[r] / SPIKE_TIER_SCALE, 1.0)))


def outlier_channel(df: pd.DataFrame, cfg: CARVEPrepConfig, tier: np.ndarray, candidate: np.ndarray,
                    gate_passed: np.ndarray, error_type: np.ndarray, is_timeseries: bool = False) -> None:
    """Flag numeric outliers and propose the column median."""
    for j, col in enumerate(df.columns):
        numeric = safe_to_numeric(df[col], errors="coerce")
        if int(numeric.notna().sum()) < cfg.min_ts_points:
            continue
        z = mad_z(numeric.to_numpy(dtype=float), cfg.mad_scale)
        median = float(numeric.median())
        replacement = int(median) if float(median).is_integer() else median
        heavy = (z > cfg.robust_z) & numeric.notna().to_numpy() & ~gate_passed[:, j]
        for r in np.flatnonzero(heavy):
            candidate[r, j] = replacement
            gate_passed[r, j] = is_timeseries
            if error_type[r, j] == ErrorType.NONE:
                error_type[r, j] = ErrorType.OUTLIER
            tier[r, j] = max(tier[r, j], tier_value(EvidenceTier.UNDIRECTED_WITNESS,
                                                    min(z[r] / SPIKE_TIER_SCALE, 1.0)))


def collect_evidence(df: pd.DataFrame, fds: list[tuple[str, str]], cfg: CARVEPrepConfig,
                     prior: np.ndarray) -> EvidenceMatrices:
    """Run the evidence channels in priority order and return their combined results."""
    prior_arr = np.asarray(prior, dtype=float)
    assert prior_arr.shape == df.shape, f"prior {prior_arr.shape} does not match the table {df.shape}"
    tier, candidate, gate, error_type = witness_tiers(df, fds, cfg)
    format_channel(df, cfg, tier, candidate, gate, error_type)
    prefix_channel(df, cfg, tier, candidate, gate, error_type)
    typo_channel(df, cfg, tier, candidate, gate, error_type)
    if bool(cfg.extra.get("is_timeseries", False)):
        spike_channel(df, cfg, tier, candidate, gate, error_type)
    else:
        outlier_channel(df, cfg, tier, candidate, gate, error_type, is_timeseries=False)
    mask_fd_on_suspect_lhs(df, fds, tier, candidate, gate, error_type)
    return EvidenceMatrices(prior_score=prior_arr, structural_evidence=structural_evidence(df, fds),
                            tier=tier, error_type=error_type, candidate=candidate, gate_passed=gate)
