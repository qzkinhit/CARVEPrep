"""Detect duplicates, formatting errors and truncated responses in instruction data."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from carveprep.config.config import ErrorType, EvidenceTier, CARVEPrepConfig
from carveprep.core.evidence.typed_channels import alphanumeric_content
from carveprep.core.evidence.witness import tier_value
from carveprep.detectors.text_injector import RESPONSE_COLUMN, TEXT_COLUMNS
from carveprep.utils.contracts import EvidenceMatrices
from carveprep.utils.normalize import clip_to_01

SHINGLE_SIZE = 3               # token n-gram length of the duplicate channel
DUPLICATE_JACCARD = 0.8        # shingle overlap above which the later copy is a near-duplicate
PRIOR_QUANTILE = 0.99          # reference-frame loss quantile the record prior is divided by
CONTRADICTION_QUANTILE = 0.95  # reference-frame loss quantile above which a response is rejected
TERMINAL_PUNCTUATION = ".!?\"')]}"   # Punctuation used to identify complete endings.

_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*[^>]*>")
_MARKUP_SPAN = re.compile(r"(\*\*|__|~~|`)(.+?)\1", re.DOTALL)
_HORIZONTAL_RUN = re.compile(r"[ \t]+")
_TRAILING_RUN = re.compile(r"[ \t]+\n")
_WORD = re.compile(r"[A-Za-z0-9']+")


def record_text(df: pd.DataFrame) -> list[str]:
    """Join the instruction, input and response into a canonical string."""
    columns = [c for c in TEXT_COLUMNS if c in df.columns]
    return [" ".join(canonical_text(v) for v in row) for row in df[columns].astype(str).to_numpy()]


def token_shingles(text: str, size: int = SHINGLE_SIZE) -> frozenset[tuple[str, ...]]:
    """Set of token n-grams of a lowercased text, or its token tuple when it is shorter than one."""
    tokens = str(text).lower().split()
    if len(tokens) < size:
        return frozenset({tuple(tokens)}) if tokens else frozenset()
    return frozenset(tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1))


def jaccard(left: frozenset, right: frozenset, shared: int) -> float:
    """Shingle Jaccard similarity from the size of the intersection."""
    union = len(left) + len(right) - shared
    return float(shared) / float(union) if union > 0 else 0.0


def near_duplicate_witness(texts: list[str],
                           threshold: float = DUPLICATE_JACCARD) -> dict[int, tuple[int, float]]:
    """Choose the earlier match with highest Jaccard similarity, breaking ties by earliest position."""
    shingles = [token_shingles(text) for text in texts]
    index: dict[tuple[str, ...], list[int]] = {}
    witness: dict[int, tuple[int, float]] = {}
    for i, shingle_set in enumerate(shingles):
        shared: Counter[int] = Counter()
        for shingle in shingle_set:
            shared.update(index.get(shingle, ()))
        best, best_score = -1, 0.0
        for earlier, count in shared.items():
            score = jaccard(shingle_set, shingles[earlier], count)
            if score > best_score or (score == best_score and 0 <= earlier < best):
                best, best_score = earlier, score
        if best >= 0 and best_score >= threshold:
            witness[i] = (best, best_score)
        for shingle in shingle_set:
            index.setdefault(shingle, []).append(i)
    return witness


def duplicate_channel(df: pd.DataFrame, tier: np.ndarray, structural: np.ndarray,
                      error_type: np.ndarray,
                      threshold: float = DUPLICATE_JACCARD) -> dict[int, tuple[int, float]]:
    """Flag near-duplicate records and return their witness map."""
    witness = near_duplicate_witness(record_text(df), threshold)
    for row, (_, score) in witness.items():
        for j in range(df.shape[1]):
            tier[row, j] = max(tier[row, j], tier_value(EvidenceTier.DIRECTED_WITNESS, score))
            structural[row, j] = max(structural[row, j], float(score))
            if error_type[row, j] == ErrorType.NONE:
                error_type[row, j] = ErrorType.DUPLICATE
    return witness


def canonical_text(text: str) -> str:
    """The response with HTML tags and markup wrappers removed and horizontal whitespace collapsed."""
    stripped = _HTML_TAG.sub(" ", str(text))
    while True:
        unwrapped = _MARKUP_SPAN.sub(r"\2", stripped)
        if unwrapped == stripped:
            break
        stripped = unwrapped
    stripped = _HORIZONTAL_RUN.sub(" ", stripped)
    return _TRAILING_RUN.sub("\n", stripped).strip()


def content_subsequence(cell: str, candidate_value: str) -> bool:
    """True when the candidate's alphanumeric characters occur in the cell in the same order."""
    source = alphanumeric_content(cell)
    target = alphanumeric_content(candidate_value)
    position = 0
    for character in target:
        position = source.find(character, position) + 1
        if position == 0:
            return False
    return True


def text_format_channel(df: pd.DataFrame, tier: np.ndarray, candidate: np.ndarray,
                        gate_passed: np.ndarray, error_type: np.ndarray) -> None:
    """Propose the canonical response wherever markup removal preserves the content order."""
    for j, column in enumerate(df.columns):
        values = df[column].astype(str).to_numpy(dtype=object)
        for row, cell in enumerate(values):
            if gate_passed[row, j]:
                continue
            canonical = canonical_text(cell)
            if canonical == str(cell) or not canonical or not content_subsequence(cell, canonical):
                continue
            candidate[row, j], gate_passed[row, j] = canonical, True
            if error_type[row, j] == ErrorType.NONE:
                error_type[row, j] = ErrorType.FORMAT
            tier[row, j] = max(tier[row, j], tier_value(EvidenceTier.DIRECTED_WITNESS, 1.0))


def interior_vocabulary(df: pd.DataFrame, column: str = RESPONSE_COLUMN) -> set[str]:
    """Collect words that occur before the end of a response."""
    vocabulary: set[str] = set()
    for other in [c for c in df.columns if c != column]:
        for text in df[other].astype(str):
            vocabulary.update(word.lower() for word in _WORD.findall(text))
    for text in df[column].astype(str):
        words = _WORD.findall(text)
        vocabulary.update(word.lower() for word in words[:-1])
    return vocabulary


def truncation_channel(df: pd.DataFrame, tier: np.ndarray, error_type: np.ndarray,
                       column: str = RESPONSE_COLUMN) -> None:
    """Flag unpunctuated endings whose final word is absent from the interior vocabulary."""
    assert column in df.columns, f"the instruction frame has no column {column!r}"
    j = int(list(df.columns).index(column))
    vocabulary = interior_vocabulary(df, column)
    for row, text in enumerate(df[column].astype(str)):
        body = text.rstrip()
        if not body or body[-1] in TERMINAL_PUNCTUATION:
            continue
        words = _WORD.findall(body)
        if not words or words[-1].lower() in vocabulary:
            continue
        tier[row, j] = max(tier[row, j], tier_value(EvidenceTier.UNDIRECTED_WITNESS, 1.0))
        if error_type[row, j] == ErrorType.NONE:
            error_type[row, j] = ErrorType.TRUNCATION


def reference_conditional_prior(record_nll: np.ndarray,
                                reference_nll: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the record prior and response rejection mask from reference losses."""
    loss = np.asarray(record_nll, dtype=float).reshape(-1)
    reference = np.asarray(reference_nll, dtype=float).reshape(-1)
    assert reference.size > 0, "the reference-conditional prior needs a scored reference frame"
    scale = float(np.quantile(reference, PRIOR_QUANTILE))
    assert scale > 0, "the reference frame's loss quantile is the prior's scale and must be positive"
    contradicted = loss > float(np.quantile(reference, CONTRADICTION_QUANTILE))
    return clip_to_01(loss / scale), contradicted


def collect_text_evidence(df: pd.DataFrame, cfg: CARVEPrepConfig, record_nll: np.ndarray,
                          reference_nll: np.ndarray) -> EvidenceMatrices:
    """Run the three text channels and the reference-conditional prior into the evidence contract."""
    threshold = float(cfg.extra.get("duplicate_jaccard", DUPLICATE_JACCARD))
    assert list(df.columns) == list(TEXT_COLUMNS), \
        f"the instruction frame must hold {TEXT_COLUMNS}, got {tuple(df.columns)}"
    n, d = df.shape
    tier = np.zeros((n, d), dtype=float)
    structural = np.zeros((n, d), dtype=float)
    candidate = np.full((n, d), None, dtype=object)
    gate_passed = np.zeros((n, d), dtype=bool)
    error_type = np.zeros((n, d), dtype=np.int8)
    duplicate_channel(df, tier, structural, error_type, threshold)
    text_format_channel(df, tier, candidate, gate_passed, error_type)
    truncation_channel(df, tier, error_type)
    prior, contradicted = reference_conditional_prior(record_nll, reference_nll)
    return EvidenceMatrices(prior_score=np.zeros((n, d), dtype=float), structural_evidence=structural,
                            tier=tier, error_type=error_type, candidate=candidate,
                            gate_passed=gate_passed, record_prior=prior,
                            label_contradicted=contradicted)
