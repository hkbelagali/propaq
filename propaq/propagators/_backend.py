"""
Convert public terms and circuits to compiled backend inputs.
"""

from __future__ import annotations

from math import isfinite
from types import SimpleNamespace
from typing import Any

from propaq.basis import Basis, Expansion, _require_basis_type
from propaq.circuits.circuit import Circuit, Parameter

check_basis_type = _require_basis_type


def check_initial_state(initial_state: object, max_bits: int) -> int:
    """
    Return `initial_state` when it is a packed state of at most `max_bits` bits.

    Args:
        initial_state: The candidate computational basis state, as an integer mask.
        max_bits: The width of the state register.

    Raises:
        ValueError: If `initial_state` is not a nonnegative integer that fits in
            `max_bits` bits.
    """
    if (
        not isinstance(initial_state, int)
        or initial_state < 0
        or initial_state.bit_length() > max_bits
    ):
        raise ValueError("initial_state must fit in the system's units")
    return initial_state


def require_n_units(expansion: Expansion) -> int:
    """
    Return the system size of `expansion`.

    Raises:
        ValueError: If the expansion has no system size.
    """
    if expansion.n_units is None:
        raise ValueError("the observable needs a system size")
    return expansion.n_units


def words(term: Basis) -> list[int]:
    """
    Return the little-endian 64-bit words of a public term.
    """
    return [(term.bits.value >> i) & ((1 << 64) - 1) for i in range(0, term.bits.n_bits, 64)]


def storage_dtype(expansion: Expansion, dtype: str | None = None) -> str:
    """
    Return the storage dtype, promoting complex observables.

    Args:
        expansion: The expansion to store.
        dtype: An explicit dtype. It takes precedence when given.

    Raises:
        ValueError: If `dtype` is None and the expansion has no basis.
    """
    if dtype is not None:
        return dtype
    if any(c.imag != 0 or not isfinite(c.real) for c in expansion.terms.values()):
        return "complex128"
    if expansion.basis is None:
        raise ValueError("an empty expansion needs a basis to choose a storage dtype")
    return expansion.basis.coefficient_dtype


def to_backend(expansion: Expansion, module: Any, *, dtype: str | None = None) -> Any:
    """
    Convert a public expansion to the storage of the compiled module.
    """
    values = {module.Term(words(t), t.n_units): c for t, c in expansion.items()}
    if not values:
        values[module.Term([0], expansion.n_units)] = 0j
    return module.TermSum(values, dtype=storage_dtype(expansion, dtype))


def from_backend(terms: Any, basis: type[Basis], n_units: int) -> Expansion:
    """
    Convert compiled storage to a public expansion.
    """
    return Expansion(
        {
            basis(sum(word << (64 * i) for i, word in enumerate(t.words)), n_units=n_units): c
            for t, c in terms.items()
        },
        basis=basis,
        n_units=n_units,
    )


def lower_circuit(
    circuit: Circuit,
    basis: type[Basis],
    module: Any,
    n_units: int,
    *,
    symbolic: bool = False,
) -> SimpleNamespace:
    """
    Convert public rotations to the circuit protocol of the compiled module.

    Args:
        circuit: The circuit to convert.
        basis: The basis class that every generator must have.
        module: The compiled module of `basis`.
        n_units: The system size that every generator must have.
        symbolic: Whether symbolic angles are allowed.

    Returns:
        An object with the converted layers.

    Raises:
        ValueError: If a generator has another basis or size, or if a phase or angle
            is not supported. A symbolic angle in a numerical run also raises it.
    """
    from propaq.compiler.dialects import function_args, function_name, functions

    action = next(fn for fn in functions(module.algebra) if function_name(fn) == "conjugate")
    accepts_phase = len(function_args(action)) == 4
    layers = []
    for layer in circuit.layers:
        values = []
        for r in layer:
            if type(r.generator) is not basis or r.generator.n_units != n_units:
                raise ValueError("circuit and observable must share a basis and system size")
            if complex(r.generator_phase) != 1 and not accepts_phase:
                raise ValueError(
                    "this basis does not accept generator_phase. Define a fourth conjugate argument"
                )
            angle: float | None
            param_index: int | None
            if isinstance(r.angle, Parameter):
                if not symbolic:
                    raise ValueError("bind symbolic angles before numerical propagation")
                angle, param_index = None, r.angle.index
            else:
                angle, param_index = float(r.angle), None
                if not isfinite(angle):
                    raise ValueError("gate actions require finite numeric angles")
            values.append(
                SimpleNamespace(
                    generator=module.Term(words(r.generator), n_units),
                    angle=angle,
                    param_index=param_index,
                    generator_phase=r.generator_phase,
                    qiskit_gate_idx=r.qiskit_gate_idx,
                )
            )
        layers.append(values)
    return SimpleNamespace(layers=layers, n_params=circuit.n_params)
