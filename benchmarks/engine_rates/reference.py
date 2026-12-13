"""Independent dense matrices from basis-local tensor definitions."""

from __future__ import annotations

import numpy as np

from propaq.basis import Basis, Expansion


def dense(expansion: Basis | Expansion) -> np.ndarray:
    """Build dense matrices through the local tensor contract."""
    result: np.ndarray | None = None
    for term, coefficient in Expansion(expansion).items():
        labels, phase = term.tensor_product()
        matrix = np.ones((1, 1), dtype=complex)
        for label in reversed(labels):
            matrix = np.kron(matrix, getattr(type(term), "local_matrix")(label))
        value = coefficient * phase * matrix
        result = value if result is None else result + value
    if result is None:
        raise ValueError("dense reference needs a nonempty expansion")
    return result
