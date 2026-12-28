"""Use randomized truncated SVD if ARPACK raises an error during TabPFN preprocessing."""
from __future__ import annotations

import tabpfn.preprocessors.reshape_feature_distribution_step as _reshape
from scipy.sparse.linalg import ArpackError
from sklearn.decomposition import TruncatedSVD

from carveprep.utils.logger import get_logger

_LOG = get_logger(__name__)


class ArpackFallbackSVD(TruncatedSVD):
    """Retry the decomposition with the randomized solver on ``ArpackError``."""

    def fit_transform(self, X, y=None):
        try:
            return super().fit_transform(X, y)
        except ArpackError as exc:
            _LOG.warning("ARPACK failed on a %s matrix (%s); recomputing the truncated SVD with the "
                         "randomized solver", getattr(X, "shape", "?"), exc)
            self.algorithm = "randomized"
            return super().fit_transform(X, y)


def patch_tabpfn_svd() -> None:
    """Install ``ArpackFallbackSVD`` in the TabPFN preprocessing module."""
    _reshape.TruncatedSVD = ArpackFallbackSVD


patch_tabpfn_svd()
