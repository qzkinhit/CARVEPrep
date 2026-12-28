"""Group collected cell evidence by error type."""
from __future__ import annotations

import numpy as np

from carveprep.config import ErrorType
from carveprep.utils.contracts import EvidenceMatrices


def route_error_types(evidence: EvidenceMatrices) -> np.ndarray:
    """Return the error type assigned to each cell."""
    return np.asarray(evidence.error_type, dtype=np.int8)


def error_type_histogram(evidence: EvidenceMatrices) -> dict[str, int]:
    """Count cells by error type, including NONE."""
    codes = route_error_types(evidence)
    return {member.name: int((codes == int(member)).sum()) for member in ErrorType}


def cells_of_type(evidence: EvidenceMatrices, error_type: ErrorType) -> np.ndarray:
    """Return a mask for cells of the specified error type."""
    return route_error_types(evidence) == int(error_type)
