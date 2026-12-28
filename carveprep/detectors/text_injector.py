"""Inject duplicates, response mismatches, formatting errors and truncations into instructions."""
from __future__ import annotations

import numpy as np
import pandas as pd

INSTRUCTION_COLUMN = "instruction"
INPUT_COLUMN = "input"
RESPONSE_COLUMN = "response"
TEXT_COLUMNS = (INSTRUCTION_COLUMN, INPUT_COLUMN, RESPONSE_COLUMN)
TEXT_ERROR_FAMILIES = ("near_duplicate", "response_mismatch", "format_noise", "truncation")

NOISE_TOKENS = ("please", "thanks", "now", "again", "briefly", "shortly")
HTML_TAGS = ("<b>", "</b>", "<br>", "<div>", "</div>", "<p>", "</p>", "<span>", "</span>")
MARKUP_MARKERS = ("**", "__", "~~", "`")
WHITESPACE_RUNS = ("  ", "   ", "\t")
TERMINAL_PUNCTUATION = ".!?"
TRUNCATION_LOW = 0.3     # earliest cut point as a share of the response length
TRUNCATION_HIGH = 0.8    # latest cut point as a share of the response length
TAGS_PER_RESPONSE = 3


def _pick_rows(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """A random subset of ``rate * n`` distinct record positions, the tabular injector's rule."""
    return rng.choice(n, size=int(rate * n), replace=False)


def _column(df: pd.DataFrame, name: str) -> int:
    """Find the position of a named instruction column."""
    assert name in df.columns, f"the instruction frame has no column {name!r}"
    return int(list(df.columns).index(name))


def _empty_mask(n: int) -> np.ndarray:
    """All-False record mask of length ``n``."""
    return np.zeros(int(n), dtype=bool)


def inject_near_duplicate(clean: pd.DataFrame, rate: float,
                          seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Replace sampled records with copies of preceding records and append a noise token."""
    rng = np.random.default_rng(seed)
    dirty = clean.copy()
    n = len(clean)
    mask = _empty_mask(n)
    targets = _pick_rows(n, rate, rng)
    pool = np.setdiff1d(np.arange(n), targets)
    j_response = _column(dirty, RESPONSE_COLUMN)
    for target in np.sort(targets):
        earlier = pool[pool < int(target)]
        if earlier.size == 0:
            continue
        source = int(rng.choice(earlier))
        for name in TEXT_COLUMNS:
            j = _column(dirty, name)
            dirty.iat[int(target), j] = str(clean.iat[source, j])
        noise = str(rng.choice(NOISE_TOKENS))
        dirty.iat[int(target), j_response] = f"{dirty.iat[int(target), j_response]} {noise}"
        mask[int(target)] = True
    return dirty, mask


def inject_response_mismatch(clean: pd.DataFrame, rate: float,
                             seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Replace the response of sampled records with the response of another record."""
    rng = np.random.default_rng(seed)
    dirty = clean.copy()
    n = len(clean)
    mask = _empty_mask(n)
    targets = _pick_rows(n, rate, rng)
    if targets.size == 0 or n < 2:
        return dirty, mask
    j_response = _column(dirty, RESPONSE_COLUMN)
    for target in targets:
        donor = int(rng.integers(0, n - 1))
        donor = donor + 1 if donor >= int(target) else donor
        dirty.iat[int(target), j_response] = str(clean.iat[donor, j_response])
        mask[int(target)] = True
    return dirty, mask


def add_format_noise(text: str, rng: np.random.Generator) -> str:
    """Insert HTML tags at token boundaries, wrap one token in markup, widen some spaces."""
    tokens = str(text).split(" ")
    marked = int(rng.integers(0, len(tokens)))
    marker = str(rng.choice(MARKUP_MARKERS))
    tokens[marked] = f"{marker}{tokens[marked]}{marker}"
    slots = rng.choice(len(tokens) + 1, size=min(TAGS_PER_RESPONSE, len(tokens) + 1), replace=False)
    for slot in sorted(slots, reverse=True):
        tokens.insert(int(slot), str(rng.choice(HTML_TAGS)))
    joined = " ".join(tokens)
    return joined.replace(" ", str(rng.choice(WHITESPACE_RUNS)), 2)


def inject_format_noise(clean: pd.DataFrame, rate: float,
                        seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Insert markup and whitespace into sampled responses, leaving the content intact."""
    rng = np.random.default_rng(seed)
    dirty = clean.copy()
    mask = _empty_mask(len(clean))
    j_response = _column(dirty, RESPONSE_COLUMN)
    for target in _pick_rows(len(clean), rate, rng):
        dirty.iat[int(target), j_response] = add_format_noise(dirty.iat[int(target), j_response], rng)
        mask[int(target)] = True
    return dirty, mask


def truncate_inside_sentence(text: str, rng: np.random.Generator) -> str:
    """Cut a response inside a word so it ends mid-sentence with an incomplete final token."""
    body = str(text)
    low = max(2, int(TRUNCATION_LOW * len(body)))
    high = max(low + 1, int(TRUNCATION_HIGH * len(body)))
    for cut in range(int(rng.integers(low, high)), low - 1, -1):
        if body[cut - 1].isalnum() and body[cut].isalnum():
            return body[:cut]
    return body[:low].rstrip(" \t\n" + TERMINAL_PUNCTUATION)


def inject_truncation(clean: pd.DataFrame, rate: float,
                      seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Cut sampled responses at a random point inside a sentence."""
    rng = np.random.default_rng(seed)
    dirty = clean.copy()
    mask = _empty_mask(len(clean))
    j_response = _column(dirty, RESPONSE_COLUMN)
    for target in _pick_rows(len(clean), rate, rng):
        body = str(dirty.iat[int(target), j_response])
        if len(body) < 8:
            continue
        dirty.iat[int(target), j_response] = truncate_inside_sentence(body, rng)
        mask[int(target)] = True
    return dirty, mask


INJECTORS = {"near_duplicate": inject_near_duplicate, "response_mismatch": inject_response_mismatch,
             "format_noise": inject_format_noise, "truncation": inject_truncation}


def inject_text(clean: pd.DataFrame, family: str, rate: float,
                seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Inject one family into a three-column instruction frame."""
    assert family in INJECTORS, f"unknown text error family {family!r}, expected one of {TEXT_ERROR_FAMILIES}"
    assert 0.0 <= rate <= 1.0, f"rate is a fraction in [0,1], got {rate}"
    return INJECTORS[family](clean, rate, seed)


def inject_text_mixture(clean: pd.DataFrame, spec: dict[str, float],
                        seed: int = 0) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Apply the specified error rates and return one record mask per family."""
    dirty = clean.copy().reset_index(drop=True)
    masks: dict[str, np.ndarray] = {}
    for step, family in enumerate(TEXT_ERROR_FAMILIES):
        rate = float(spec.get(family, 0.0))
        if rate <= 0.0:
            masks[family] = _empty_mask(len(clean))
            continue
        dirty, mask = inject_text(dirty, family, rate, seed + 100 * step)
        masks[family] = mask
    return dirty, masks


def text_error_spec(rho: float, error_type: str = "mixture") -> dict[str, float]:
    """Set the injection rate for one or all text error families."""
    if error_type == "mixture":
        return {family: float(rho) for family in TEXT_ERROR_FAMILIES}
    assert error_type in TEXT_ERROR_FAMILIES, f"unknown text error family {error_type!r}"
    return {error_type: float(rho)}
