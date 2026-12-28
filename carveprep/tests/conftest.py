"""Build shared datasets, corruption masks and configurations for the tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from carveprep.config import ErrorType, EvidenceTier, CARVEPrepConfig, PriorBackend
from carveprep.utils.contracts import DatasetBlob, EvidenceMatrices

N_GROUPS = 40
PER_GROUP = 10
B_VALUES = ("b0", "b1", "b2", "b3")
C_VALUES = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
INJECTION_RATE = 0.10


def make_fd_table(n_groups: int = N_GROUPS, per_group: int = PER_GROUP, seed: int = 0) -> pd.DataFrame:
    """Generate a table with two dependencies and a label determined by the group key."""
    rng = np.random.default_rng(seed)
    key, b_code, c_code, label = [], [], [], []
    for k in range(n_groups):
        key += [f"g{k:02d}"] * per_group
        b_code += [B_VALUES[k % len(B_VALUES)]] * per_group
        c_code += [C_VALUES[k % len(C_VALUES)]] * per_group
        label += ["pos" if k < n_groups // 2 else "neg"] * per_group
    n = n_groups * per_group
    return pd.DataFrame({"key": key, "b_code": b_code, "c_code": c_code,
                         "reading": np.round(rng.normal(size=n), 3), "label": label})


def _other_value(values: tuple[str, ...], current: str, rng: np.random.Generator) -> str:
    """A value of the same column that differs from ``current`` (a same-distribution violation)."""
    choices = [v for v in values if v != current]
    return str(rng.choice(choices))


def corrupt_fd_table(clean: pd.DataFrame, rate: float = INJECTION_RATE,
                     seed: int = 1) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Inject dependency violations into ``b_code`` and typos into ``c_code``."""
    rng = np.random.default_rng(seed)
    dirty = clean.copy()
    n, d = clean.shape
    n_hit = max(1, int(round(rate * n)))
    cols = list(clean.columns)
    fd_mask = np.zeros((n, d), dtype=bool)
    typo_mask = np.zeros((n, d), dtype=bool)

    fd_rows = rng.choice(n, n_hit, replace=False)
    j_b = cols.index("b_code")
    for i in fd_rows:
        dirty.iat[i, j_b] = _other_value(B_VALUES, str(clean.iat[i, j_b]), rng)
        fd_mask[i, j_b] = True

    typo_of = {v: v[:-1] + "q" for v in C_VALUES}
    typo_rows = rng.choice(n, n_hit, replace=False)
    j_c = cols.index("c_code")
    for i in typo_rows:
        dirty.iat[i, j_c] = typo_of[str(clean.iat[i, j_c])]
        typo_mask[i, j_c] = True
    return dirty, fd_mask, typo_mask


def recall_at_budget(score: np.ndarray, truth: np.ndarray, budget: float) -> float:
    """Fraction of the true cells/records that fall inside the top ``budget`` share by score."""
    s = np.asarray(score, dtype=float).reshape(-1)
    t = np.asarray(truth, dtype=bool).reshape(-1)
    assert s.shape == t.shape, f"score {s.shape} and truth {t.shape} must be aligned"
    if not t.any():
        return 0.0
    k = max(1, int(np.ceil(budget * s.size)))
    picked = np.zeros(s.size, dtype=bool)
    picked[np.argsort(-s, kind="stable")[:k]] = True
    return float((picked & t).sum()) / float(t.sum())


def zero_prior(df: pd.DataFrame) -> np.ndarray:
    """Supply a zero cell prior to isolate the typed evidence channels."""
    return np.zeros(df.shape, dtype=float)


def make_evidence(tier: np.ndarray, prior: np.ndarray | None = None,
                  structural: np.ndarray | None = None, candidate: np.ndarray | None = None,
                  gate: np.ndarray | None = None, error_type: np.ndarray | None = None,
                  contradicted: np.ndarray | None = None) -> EvidenceMatrices:
    """Hand-built ``EvidenceMatrices`` for the ranking and allocation unit tests."""
    t = np.asarray(tier, dtype=float)
    zeros = np.zeros_like(t)
    return EvidenceMatrices(
        label_contradicted=(None if contradicted is None else np.asarray(contradicted, dtype=bool)),
        prior_score=zeros.copy() if prior is None else np.asarray(prior, dtype=float),
        structural_evidence=zeros.copy() if structural is None else np.asarray(structural, dtype=float),
        tier=t,
        error_type=(np.where(t >= EvidenceTier.UNDIRECTED_WITNESS, int(ErrorType.FD_VIOLATION),
                             int(ErrorType.NONE)).astype(np.int8) if error_type is None
                    else np.asarray(error_type, dtype=np.int8)),
        candidate=(np.full(t.shape, None, dtype=object) if candidate is None
                   else np.asarray(candidate, dtype=object)),
        gate_passed=((t >= EvidenceTier.DIRECTED_WITNESS) if gate is None
                     else np.asarray(gate, dtype=bool)),
    )


@pytest.fixture(scope="session")
def cfg() -> CARVEPrepConfig:
    """Use logistic regression and a small bootstrap for CPU tests."""
    return CARVEPrepConfig(prior_backend=PriorBackend.LOGREG, prior_k_folds=3, prior_max_rows=1000,
                      bootstrap_n=50, device="cpu", adoption_probe="proxy", seed=0,
                      action_rule="evidence", repair_free_budget=False)


@pytest.fixture(scope="session")
def lgbm_cfg(cfg: CARVEPrepConfig) -> CARVEPrepConfig:
    """Same configuration with the LightGBM prior backend (used by the signal tests)."""
    return cfg.with_updates(prior_backend=PriorBackend.LIGHTGBM)


@pytest.fixture(scope="session")
def fd_table() -> pd.DataFrame:
    """The clean synthetic FD table."""
    return make_fd_table()


@pytest.fixture(scope="session")
def corrupted_fd_table(fd_table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(dirty, fd_violation_mask, typo_mask) for the clean synthetic FD table."""
    return corrupt_fd_table(fd_table)


@pytest.fixture(scope="session")
def synthetic_fds() -> list[tuple[str, str]]:
    """The FD set Sigma of the synthetic table."""
    return [("key", "b_code"), ("key", "c_code")]


@pytest.fixture(scope="session")
def hospitals_small() -> DatasetBlob:
    """Hospitals capped at 300 records: the allocation mechanism fixture."""
    from tools.dataset_io import load_dataset
    return load_dataset("hospitals", max_rows=300, seed=0)


@pytest.fixture(scope="session")
def hospitals_smoke() -> DatasetBlob:
    """Hospitals capped at 200 records: the end-to-end smoke fixture."""
    from tools.dataset_io import load_dataset
    return load_dataset("hospitals", max_rows=200, seed=0)
