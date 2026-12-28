"""Compute the ranking scores used by the record selection baselines."""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

EPSILON = 1e-12
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
DSIR_DIMENSION = 4096
DSIR_NGRAM = 2


@dataclass
class Pool:
    """Training features and row text for record scoring."""
    X: np.ndarray
    texts: list[str] = field(default_factory=list)


@dataclass
class Reference:
    """Clean reference data for record scoring."""
    X: np.ndarray
    y: np.ndarray
    texts: list[str] = field(default_factory=list)


def _rank_scores(selected: list[int], n: int) -> np.ndarray:
    """Convert a selection order to descending scores."""
    scores = np.full(n, -1.0, dtype=float)
    for position, index in enumerate(selected):
        scores[int(index)] = float(len(selected) - position)
    return scores


def hashed_ngram_counts(texts: list[str], dimension: int = DSIR_DIMENSION,
                        ngram: int = DSIR_NGRAM) -> np.ndarray:
    """Count word n-grams in fixed CRC32 hash bins."""
    counts = np.zeros((len(texts), dimension), dtype=float)
    for i, text in enumerate(texts):
        tokens = TOKEN_PATTERN.findall((text or "").lower())
        for n in range(1, ngram + 1):
            for j in range(len(tokens) - n + 1):
                gram = " ".join(tokens[j:j + n]).encode("utf-8")
                counts[i, zlib.crc32(gram) % dimension] += 1.0
    return counts


def score_dsir(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
               reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Importance resampling toward the reference distribution (Gumbel top-k)."""
    counts = hashed_ngram_counts(pool.texts)
    target = hashed_ngram_counts(reference.texts).sum(axis=0)
    pool_total = counts.sum(axis=0) + 1.0
    proposal = pool_total / pool_total.sum()
    target_total = target + 1.0
    goal = target_total / target_total.sum()
    log_weight = counts @ (np.log(goal) - np.log(proposal))
    log_weight -= log_weight.mean()
    rng = np.random.default_rng(seed)
    gumbel = -np.log(-np.log(rng.uniform(low=1e-12, high=1.0, size=len(pool.texts))))
    order = np.argsort(-(log_weight + gumbel), kind="stable")[:keep]
    return _rank_scores([int(i) for i in order], len(pool.texts))


def score_el2n(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
               reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Error L2 norm of the probe's prediction against the record's own label."""
    assert probe_proba is not None, "EL2N needs probe probabilities on the pool"
    onehot = np.zeros_like(probe_proba)
    onehot[np.arange(len(labels)), labels] = 1.0
    return np.linalg.norm(probe_proba - onehot, axis=1)


def _reference_own_label_logprob(pool: Pool, labels: np.ndarray, reference: Reference,
                                 seed: int) -> np.ndarray:
    """Log-probability a clean-reference model assigns to each record's own label."""
    n = pool.X.shape[0]
    if len(np.unique(reference.y)) < 2:
        only = int(np.asarray(reference.y).reshape(-1)[0])
        return np.log(np.where(labels == only, 1.0 - EPSILON, EPSILON))
    model = LogisticRegression(max_iter=300, random_state=seed).fit(reference.X, reference.y)
    proba = model.predict_proba(pool.X)
    position = {int(c): j for j, c in enumerate(model.classes_)}
    own = np.full(n, EPSILON, dtype=float)
    for i in range(n):
        column = position.get(int(labels[i]))
        if column is not None:
            own[i] = proba[i, column]
    return np.log(own + EPSILON)


def score_influence(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
                    reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Return the observed-label log likelihood under the reference model."""
    return _reference_own_label_logprob(pool, labels, reference, seed)


def score_rho_loss(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
                   reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Reducible holdout loss: the pool probe's loss minus the holdout model's loss."""
    assert probe_proba is not None, "reducible holdout loss needs probe probabilities"
    current = -np.log(probe_proba[np.arange(len(labels)), labels] + EPSILON)
    holdout = -_reference_own_label_logprob(pool, labels, reference, seed)
    return current - holdout


def score_dataoob(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
                  reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Average classification correctness over the models for which each record was out of bag."""
    n = pool.X.shape[0]
    votes = np.zeros(n)
    counts = np.zeros(n)
    rng = np.random.default_rng(seed)
    for _ in range(50):
        bag = rng.integers(0, n, n)
        oob = np.setdiff1d(np.arange(n), np.unique(bag))
        if len(oob) < 2 or len(np.unique(labels[bag])) < 2:
            continue
        model = LogisticRegression(max_iter=300, random_state=seed).fit(pool.X[bag], labels[bag])
        votes[oob] += (model.predict(pool.X[oob]) == labels[oob]).astype(float)
        counts[oob] += 1.0
    counts[counts == 0] = 1.0
    return votes / counts


def score_forgetting(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
                     reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Return the negative count of correct-to-incorrect transitions across training epochs."""
    from sklearn.linear_model import SGDClassifier
    n = pool.X.shape[0]
    events = np.zeros(n)
    previous = np.zeros(n, dtype=bool)
    model = SGDClassifier(loss="log_loss", random_state=seed, max_iter=1, tol=None,
                          warm_start=True)
    classes = np.unique(labels)
    for _epoch in range(30):
        model.partial_fit(pool.X, labels, classes=classes)
        correct = (model.predict(pool.X) == labels)
        events += previous & ~correct
        previous = correct
    return -events


def score_herding(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
                  reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Select records greedily to bring the sample mean closer to the pool mean."""
    X = pool.X
    n = X.shape[0]
    target = X.mean(axis=0)
    chosen: list[int] = []
    running = np.zeros_like(target)
    mask = np.ones(n, dtype=bool)
    for t in range(min(keep, n)):
        cand = (running[None, :] + X) / (t + 1)
        d = np.linalg.norm(cand - target[None, :], axis=1)
        d[~mask] = np.inf
        i = int(np.argmin(d))
        chosen.append(i)
        running = running + X[i]
        mask[i] = False
    return _rank_scores(chosen, n)


def score_grand(pool: Pool, labels: np.ndarray, probe_proba: np.ndarray | None,
                reference: Reference, seed: int, keep: int) -> np.ndarray:
    """Return the negative product of the EL2N score and feature norm."""
    err = np.linalg.norm(probe_proba - np.eye(probe_proba.shape[1])[labels], axis=1)
    phi = np.linalg.norm(pool.X, axis=1)
    return -(err * phi)


SCORERS = {"dsir": score_dsir, "el2n": score_el2n, "influence": score_influence,
           "rho_loss": score_rho_loss,
           "dataoob": score_dataoob, "forgetting": score_forgetting,
           "herding": score_herding, "grand": score_grand}
NEEDS_LABELS = frozenset({"el2n", "influence", "rho_loss", "dataoob", "forgetting", "grand"})
NEEDS_PROBE = frozenset({"el2n", "rho_loss", "grand"})
