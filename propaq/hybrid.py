"""
Hybrid Schrodinger-Heisenberg expectation values.

A circuit `C = C1 C2` splits the expectation value of an observable into two parts. The
Heisenberg part propagates the observable through `C1`. The Schrodinger part builds the
state `C2|Psi_0>` as a matrix product state with quimb. `hybrid_expectation_value`
contracts the two parts in one native call.

Install the optional `hybrid` extra with `pip install propaq[hybrid]`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from propaq._rust_core import hybrid_expectation, hybrid_expectation_raw
from propaq.basis import Basis, Expansion
from propaq.datatypes import MajoranaTermSum, PauliTermSum
from propaq.datatypes.majorana.termsum import is_majorana_term_sum
from propaq.datatypes.pauli.termsum import is_pauli_term_sum

if TYPE_CHECKING:
    from qiskit import QuantumCircuit
    from quimb.tensor import MatrixProductState

    from propaq.datatypes import AbstractTermSum

__all__ = ["hybrid_expectation_value"]


def _build_mps(circuit2: QuantumCircuit, initial_state: int) -> Any:
    """
    Build the matrix product state of `circuit2` on a basis state with quimb.
    """
    import qiskit.qasm2 as qasm2
    import quimb.tensor as qtn
    from qiskit import QuantumCircuit

    n = circuit2.num_qubits
    full = QuantumCircuit(n)
    for q in range(n):
        if (initial_state >> q) & 1:
            full.x(q)
    full.compose(circuit2, inplace=True)

    circ = qtn.CircuitMPS.from_openqasm2_str(qasm2.dumps(full))
    return circ.psi


def _is_mps(obj: object) -> bool:
    """
    Return whether an object is a quimb `MatrixProductState`.
    """
    try:
        import quimb.tensor as qtn
    except ImportError:
        return False
    return isinstance(obj, qtn.MatrixProductState)


def _to_pauli_term_sum(term_sum: AbstractTermSum) -> PauliTermSum:
    """
    Return a named term sum as a `PauliTermSum`.

    Raises:
        TypeError: If the term sum has an unsupported type.
    """
    if is_pauli_term_sum(term_sum):
        return term_sum
    if not is_majorana_term_sum(term_sum):
        raise TypeError(f"Unsupported term sum type: {type(term_sum)!r}")
    wrapped: MajoranaTermSum = MajoranaTermSum(dtype=term_sum.dtype)
    wrapped.merge(term_sum)
    return PauliTermSum.from_sparse_pauli_op(wrapped.to_sparse_pauli_op())


def _normalize_mps_arrays(mps: Any) -> list[np.ndarray]:
    """
    Return the site tensors of a matrix product state as complex rank-3 arrays.

    Each array has the shape `(left_bond, physical, right_bond)`. The function adds bonds
    of size 1 at the open boundaries.
    """
    n = mps.L
    arrays = []
    for i in range(n):
        left = mps.bond(i - 1, i) if i > 0 else None
        right = mps.bond(i, i + 1) if i < n - 1 else None
        phys = mps.site_ind(i)
        want = tuple(ix for ix in (left, phys, right) if ix is not None)
        arr = mps[i].transpose(*want).data
        if left is None:
            arr = arr.reshape(1, *arr.shape)
        if right is None:
            arr = arr.reshape(*arr.shape, 1)
        arrays.append(np.ascontiguousarray(arr, dtype=np.complex128))
    return arrays


def _generic_expectation(terms: Any, basis: Any, mps_arrays: list[np.ndarray]) -> complex:
    """
    Contract a term sum of a compiled basis with a matrix product state.

    The `basis` argument is a compiled module. Its `local_table` gives the matrix of each
    local label, and its `export_terms` gives the terms as raw words.

    Raises:
        ValueError: If the basis has no local matrices or does not match the state.
    """
    bits = getattr(basis.basis, "tensor_bits_per_site", basis.bits_per_unit)
    if not 1 <= bits <= 8:
        raise ValueError("hybrid contraction requires from 1 through 8 bits per tensor label")
    local_dim, flat = basis.local_table()
    if local_dim == 0:
        raise ValueError(
            "this basis has no local matrices. Set local_dim and local_matrix in its Basis subclass"
        )
    flat = np.asarray(flat, dtype=np.float64)
    table = np.ascontiguousarray(flat[0::2] + 1j * flat[1::2], dtype=np.complex128)
    n_labels = table.size // (local_dim * local_dim)
    bits = n_labels.bit_length() - 1
    words_b, coeffs_b, stride = basis.export_terms(terms)
    words = np.frombuffer(words_b, dtype="<u8").astype(np.uint64).reshape(-1, stride)
    coeffs = np.frombuffer(coeffs_b, dtype="<c16").astype(np.complex128)
    n_sites = len(mps_arrays)
    for a in mps_arrays:
        if a.shape[1] != local_dim:
            raise ValueError(
                f"MPS physical dimension {a.shape[1]} does not match the basis local dimension {local_dim}"
            )
    # A term must not act on units beyond the MPS.
    used = n_sites * bits
    if words.size and stride * 64 > used:
        for w in range(stride):
            lo = w * 64
            if lo + 64 <= used:
                continue
            keep = max(0, used - lo)
            mask = np.uint64((1 << keep) - 1)
            if np.any(words[:, w] & ~mask):
                raise ValueError(f"the observable acts on more than the {n_sites} units of the MPS")
    return complex(hybrid_expectation_raw(words, coeffs, bits, local_dim, table, mps_arrays))


def _expansion_expectation(observable: Basis | Expansion, mps_arrays: list[np.ndarray]) -> complex:
    """
    Contract a basis term or an expansion with a matrix product state.

    Raises:
        ValueError: If the local matrices are not valid or do not match the state.
    """
    expansion = Expansion(observable)
    basis = expansion.basis
    n_sites = len(mps_arrays)
    if basis is None or expansion.n_units != n_sites:
        raise ValueError("the observable and MPS must have the same system size")
    dim = getattr(basis, "local_dim", None)
    matrix = getattr(basis, "local_matrix", None)
    if not isinstance(dim, int) or dim < 1 or not callable(matrix):
        raise ValueError("hybrid contraction requires local_dim and local_matrix on the basis")
    bits = getattr(basis, "tensor_bits_per_site", basis.bits_per_unit())
    if not 1 <= bits <= 8:
        raise ValueError("hybrid contraction requires from 1 through 8 bits per tensor label")
    table = np.asarray([matrix(label) for label in range(1 << bits)], dtype=np.complex128)
    if table.shape != (1 << bits, dim, dim) or not np.array_equal(table[0], np.eye(dim)):
        raise ValueError("local matrices must match local_dim and label zero must be identity")
    packed = np.zeros((len(expansion), (n_sites * bits + 63) // 64), dtype=np.uint64)
    coefficients = np.empty(len(expansion), dtype=np.complex128)
    for row, (term, coeff) in enumerate(expansion.items()):
        labels, phase = term.tensor_product()
        if len(labels) != n_sites:
            raise ValueError("tensor_product must return one label per site")
        for site, label in enumerate(labels):
            if not isinstance(label, int) or not 0 <= label < len(table):
                raise ValueError("tensor_product returned an invalid local matrix label")
            word, shift = divmod(site * bits, 64)
            packed[row, word] |= np.uint64((label << shift) & ((1 << 64) - 1))
            if shift + bits > 64:
                packed[row, word + 1] |= np.uint64(label >> (64 - shift))
        coefficients[row] = coeff * phase
    return hybrid_expectation_raw(packed, coefficients, bits, dim, table.ravel(), mps_arrays)


def hybrid_expectation_value(
    propagated_observable: AbstractTermSum | Basis | Expansion,
    circuit2: QuantumCircuit | MatrixProductState,
    initial_state: int = 0,
    *,
    basis: Any = None,
) -> float:
    """
    Compute the expectation value of a propagated observable in a second state.

    The observable is the result of the Heisenberg propagation through the first part of
    the circuit. The state is the result of the second part.

    Args:
        propagated_observable: The propagated observable.
        circuit2: The second part of the circuit as a Qiskit `QuantumCircuit`, or its
            final state as a quimb `MatrixProductState`.
        initial_state: The computational reference state as an integer. Bit `q` gives
            qubit `q`. The function uses it only with a `QuantumCircuit`.
        basis: The compiled module of the basis if `propagated_observable` is a term
            sum of that module. In that case, `circuit2` must be a matrix product
            state with the physical dimension `local_dim`. None applies to all other
            observables.

    Returns:
        The real expectation value.

    Raises:
        ValueError: If the observable and state differ in size, or if the value has
            an imaginary part. The function also raises it for a basis without local
            matrices, or if `basis` is given for an observable that has a basis.
        TypeError: If `basis` is given without a matrix product state, or if the
            observable has an unsupported type.
    """
    if isinstance(propagated_observable, Basis | Expansion):
        if basis is not None:
            raise ValueError("the observable already specifies its basis")
        mps = circuit2 if _is_mps(circuit2) else _build_mps(circuit2, initial_state)
        value = _expansion_expectation(propagated_observable, _normalize_mps_arrays(mps))
        if abs(value.imag) > 1e-9 * max(1.0, abs(value.real)):
            raise ValueError("hybrid_expectation_value requires a real expectation")
        return float(value.real)
    if basis is not None:
        if not _is_mps(circuit2):
            raise TypeError("a generic basis needs an MPS for the Schrodinger half")
        value = _generic_expectation(propagated_observable, basis, _normalize_mps_arrays(circuit2))
        return float(value.real)
    theta = _to_pauli_term_sum(propagated_observable)
    mps = circuit2 if _is_mps(circuit2) else _build_mps(circuit2, initial_state)
    mps_arrays = _normalize_mps_arrays(mps)
    return hybrid_expectation(theta, mps_arrays)
