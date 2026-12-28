"""Test the randomized SVD fallback in TabPFN preprocessing."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse.linalg import ArpackError
from sklearn.decomposition import TruncatedSVD

tabpfn = pytest.importorskip("tabpfn")

import tabpfn.preprocessors.reshape_feature_distribution_step as reshape  # noqa: E402

from carveprep.models.tabpfn_compat import ArpackFallbackSVD  # noqa: E402


def test_tabpfn_builds_its_svd_from_the_fallback_class() -> None:
    assert reshape.TruncatedSVD is ArpackFallbackSVD
    transformers = reshape.get_all_global_transformers(num_examples=200, num_features=14)
    svd = transformers["svd"].transformer_list[1][1].named_steps["svd"]
    assert isinstance(svd, ArpackFallbackSVD) and svd.algorithm == "arpack"


def test_an_arpack_failure_is_recomputed_with_the_randomized_solver(monkeypatch) -> None:
    original = TruncatedSVD.fit_transform
    calls: list[str] = []

    def flaky(self, X, y=None):
        calls.append(self.algorithm)
        if self.algorithm == "arpack":
            raise ArpackError(-9999)
        return original(self, X, y)

    monkeypatch.setattr(TruncatedSVD, "fit_transform", flaky)
    X = np.random.default_rng(0).normal(size=(40, 14))
    out = ArpackFallbackSVD(algorithm="arpack", n_components=7, random_state=0).fit_transform(X)
    assert calls == ["arpack", "randomized"] and out.shape == (40, 7)


def test_a_working_arpack_call_is_left_alone() -> None:
    X = np.random.default_rng(0).normal(size=(40, 14))
    ours = ArpackFallbackSVD(algorithm="arpack", n_components=7, random_state=0).fit_transform(X)
    theirs = TruncatedSVD(algorithm="arpack", n_components=7, random_state=0).fit_transform(X)
    assert np.allclose(np.abs(ours), np.abs(theirs))
