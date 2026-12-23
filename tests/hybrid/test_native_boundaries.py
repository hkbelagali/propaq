"""
Native MPS normalization errors require no optional tensor framework.
"""

import numpy as np
import pytest

from propaq import Pauli, PauliString, PauliTermSum, _rust_core


@pytest.mark.parametrize("amplitude", [0.0, np.nan, np.inf])
@pytest.mark.parametrize("generic", [False, True])
def test_invalid_mps_norm_raises(amplitude, generic):
    tensors = [np.array([amplitude, 0.0], dtype=np.complex128).reshape(1, 2, 1)]
    with pytest.raises(ValueError, match="norm must be positive and finite"):
        if generic:
            table = np.asarray(
                [Pauli.local_matrix(label) for label in range(4)], dtype=np.complex128
            )
            _rust_core.hybrid_expectation_raw(
                np.zeros((1, 1), dtype=np.uint64),
                np.ones(1, dtype=np.complex128),
                2,
                2,
                table.ravel(),
                tensors,
            )
        else:
            observable = PauliTermSum({PauliString(0, z=0, n_qubits=1): 1.0})
            _rust_core.hybrid_expectation(observable, tensors)


def test_local_dimension_overflow_is_value_error():
    tensors = [np.array([1.0, 0.0], dtype=np.complex128).reshape(1, 2, 1)]
    with pytest.raises(ValueError, match="dimension squared overflows"):
        _rust_core.hybrid_expectation_raw(
            np.zeros((1, 1), dtype=np.uint64),
            np.ones(1, dtype=np.complex128),
            2,
            (1 << 63) + 1,
            np.ones(1, dtype=np.complex128),
            tensors,
        )


def test_observable_cannot_act_beyond_mps_sites():
    tensors = [np.array([1.0, 0.0], dtype=np.complex128).reshape(1, 2, 1)]
    table = np.asarray([Pauli.local_matrix(label) for label in range(4)], dtype=np.complex128)
    with pytest.raises(ValueError, match="beyond the MPS"):
        _rust_core.hybrid_expectation_raw(
            np.array([[4]], dtype=np.uint64),
            np.ones(1, dtype=np.complex128),
            2,
            2,
            table.ravel(),
            tensors,
        )
