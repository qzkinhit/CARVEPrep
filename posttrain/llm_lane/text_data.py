"""Load or generate instructions and split them into training, reference and test sets."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from carveprep.detectors.text_injector import TEXT_COLUMNS

ALPACA_DATASET = "tatsu-lab/alpaca"
ALPACA_SOURCE_RECORDS = 52_002
POOL_RECORDS = 5000
TRAIN_RECORDS = 3500
REFERENCE_RECORDS = 200
TEST_RECORDS = 500
VOCABULARY = (
    "harbour", "lantern", "meadow", "cricket", "voyage", "kettle", "puzzle", "granite",
    "wander", "silver", "orchard", "beacon", "cavern", "dolphin", "ember", "falcon",
    "gallery", "hollow", "ivory", "jungle", "kernel", "ladder", "marble", "nectar",
    "orbit", "pebble", "quarry", "ribbon", "saddle", "timber", "urchin", "velvet",
    "walnut", "yonder", "zephyr", "anchor", "bramble", "compass", "drifter", "fabric",
    "glimmer", "hazel", "insect", "jasper", "kindle", "lumber", "mantle", "novice",
    "outlet", "parcel", "quiver", "rustic", "socket", "trellis", "upland", "wisdom",
)
GENERATED_RESPONSE_TOKENS = (26, 34)
GENERATED_INSTRUCTION_TOKENS = (8, 14)
GENERATED_INPUT_TOKENS = (4, 8)


@dataclass(frozen=True)
class TextSplit:
    """Training, reference and test records for text experiments."""
    train_df: pd.DataFrame        # clean training records
    reference_df: pd.DataFrame    # Reference records for adoption.
    test_df: pd.DataFrame         # Held-out evaluation records.


def load_alpaca(n_records: int = POOL_RECORDS, seed: int = 0) -> pd.DataFrame:
    """Read the Alpaca instruction set from the local Hugging Face cache and sample ``n_records``."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    table = load_dataset(ALPACA_DATASET, split="train").to_pandas()
    frame = pd.DataFrame({"instruction": table["instruction"].astype(str),
                          "input": table["input"].astype(str),
                          "response": table["output"].astype(str)})
    frame = frame[frame["response"].str.strip().str.len() > 0].reset_index(drop=True)
    index = np.random.default_rng(seed).permutation(len(frame))[:int(n_records)]
    return frame.iloc[np.sort(index)].reset_index(drop=True)


def _sentence(rng: np.random.Generator, span: tuple[int, int], terminal: str) -> str:
    """A sentence of words drawn from the closed vocabulary, closed by ``terminal``."""
    count = int(rng.integers(span[0], span[1] + 1))
    return " ".join(str(w) for w in rng.choice(VOCABULARY, size=count, replace=True)) + terminal


def generated_pool(n_records: int, seed: int = 0) -> pd.DataFrame:
    """A pool of generated instruction records with a closed vocabulary and terminated responses."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(int(n_records)):
        rows.append({"instruction": _sentence(rng, GENERATED_INSTRUCTION_TOKENS, "?"),
                     "input": _sentence(rng, GENERATED_INPUT_TOKENS, ".") if rng.random() < 0.5 else "",
                     "response": _sentence(rng, GENERATED_RESPONSE_TOKENS, ".")})
    return pd.DataFrame(rows, columns=list(TEXT_COLUMNS))


def load_pool(corpus: str, n_records: int = POOL_RECORDS, seed: int = 0) -> pd.DataFrame:
    """Load the requested Alpaca or synthetic instruction pool."""
    assert corpus in ("alpaca", "generated"), f"unknown instruction pool {corpus!r}"
    return load_alpaca(n_records, seed) if corpus == "alpaca" else generated_pool(n_records, seed)


def build_text_split(pool: pd.DataFrame, seed: int = 0, n_train: int = TRAIN_RECORDS,
                     n_reference: int = REFERENCE_RECORDS, n_test: int = TEST_RECORDS) -> TextSplit:
    """Cut a pool into training records, a clean reference frame and clean held-out records."""
    total = n_train + n_reference + n_test
    assert len(pool) >= total, f"the pool holds {len(pool)} records, the split needs {total}"
    order = np.random.default_rng(seed).permutation(len(pool))

    def take(start: int, count: int) -> pd.DataFrame:
        """The ``count`` records of the shuffled pool starting at ``start``."""
        return pool.iloc[order[start:start + count]].reset_index(drop=True)

    return TextSplit(train_df=take(0, n_train), reference_df=take(n_train, n_reference),
                     test_df=take(n_train + n_reference, n_test))
