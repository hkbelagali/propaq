"""
Register custom decompositions for Qiskit instruction names and Cirq gate types.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from qiskit.circuit import Instruction

from propaq.circuits.adapters.gates import NATIVE_GATES, _Rep

if TYPE_CHECKING:
    import cirq

QiskitTermsFn = Callable[[Instruction, list[int], int, _Rep], list[list[tuple[Any, Any]]]]
CirqTermsFn = Callable[["cirq.Operation", list[int], int, _Rep], list[list[tuple[Any, Any]]]]

_QISKIT_REGISTRY: dict[str, tuple[QiskitTermsFn, bool]] = {}
_CIRQ_REGISTRY: dict[type, tuple[CirqTermsFn, bool]] = {}
_VALIDATED: set[tuple[object, _Rep]] = set()


def register_qiskit_gate(name: str, terms_fn: QiskitTermsFn, *, validate: bool = True) -> None:
    """
    Register a custom decomposition for a Qiskit instruction name.

    The registered function replaces the transpiler decomposition for that gate.

    The function `terms_fn(instr, q_indices, width, rep)` must return a list of groups.
    Each group is a list of generator and angle pairs. Build the generators with
    `propaq.circuits.pauli_rotation_generator`. Use the supplied `q_indices` and `width`,
    because a decomposition can call the function for different qubits.

    Args:
        name: The Qiskit instruction name, such as `"ccx"`.
        terms_fn: The function that returns the decomposition.
        validate: Whether to compare the decomposition with the built-in result at
            the first use of the gate. A mismatch raises `GateValidationError`.

    Raises:
        ValueError: If `name` is already a native gate.
    """
    if name in NATIVE_GATES:
        raise ValueError(
            f"propaq: {name!r} is already a native gate and cannot be overridden via "
            "register_qiskit_gate."
        )
    _QISKIT_REGISTRY[name] = (terms_fn, validate)
    _VALIDATED.difference_update({key for key in _VALIDATED if key[0] == name})


def register_cirq_gate(gate_type: type, terms_fn: CirqTermsFn, *, validate: bool = True) -> None:
    """
    Register a custom decomposition for a Cirq gate type.

    The registered function replaces the Cirq decomposition for that gate. The type of
    the gate must match exactly. A base class does not match its subclasses.

    The function `terms_fn(op, q_indices, width, rep)` must return a list of groups.
    Each group is a list of generator and angle pairs. Build the generators with
    `propaq.circuits.pauli_rotation_generator`. Use the supplied `q_indices` and `width`,
    because a decomposition can call the function for different qubits.

    Args:
        gate_type: The exact Cirq gate type.
        terms_fn: The function that returns the decomposition.
        validate: Whether to compare the decomposition with the built-in result at
            the first use of the gate. A mismatch raises `GateValidationError`.

    Raises:
        ValueError: If `gate_type` is already a native gate.
    """
    import cirq

    native_types = (
        cirq.ZPowGate,
        cirq.XPowGate,
        cirq.YPowGate,
        cirq.CZPowGate,
        cirq.PhasedISwapPowGate,
        cirq.ZZPowGate,
        cirq.XXPowGate,
        cirq.YYPowGate,
        cirq.SwapPowGate,
    )
    if issubclass(gate_type, native_types):
        raise ValueError(
            f"propaq: {gate_type!r} is already a native gate type and cannot be "
            "overridden via register_cirq_gate."
        )
    _CIRQ_REGISTRY[gate_type] = (terms_fn, validate)
    _VALIDATED.difference_update({key for key in _VALIDATED if key[0] == gate_type})


def _dispatch_qiskit(
    name: str, instr: Instruction, q_indices: list[int], width: int, rep: _Rep
) -> list[list[tuple[Any, Any]]] | None:
    """
    Return the registered terms for `name`, or None if there is no registration.

    The function validates the first use of each name and representation.
    """
    entry = _QISKIT_REGISTRY.get(name)
    if entry is None:
        return None
    terms_fn, validate = entry

    cache_key = (name, rep)
    if validate and cache_key not in _VALIDATED:
        from propaq.circuits.adapters.validation import validate_qiskit_gate

        validate_qiskit_gate(name, terms_fn, instr, q_indices, width, rep)
        _VALIDATED.add(cache_key)

    return terms_fn(instr, q_indices, width, rep)


def _dispatch_cirq(
    op: cirq.Operation, q_indices: list[int], width: int, rep: _Rep
) -> list[list[tuple[Any, Any]]] | None:
    """
    Return the registered terms for the gate type, or None if there is no registration.

    The function validates the first use of each gate type and representation.
    """
    gate = op.gate
    if gate is None:
        return None
    entry = _CIRQ_REGISTRY.get(type(gate))
    if entry is None:
        return None
    terms_fn, validate = entry

    cache_key = (type(gate), rep)
    if validate and cache_key not in _VALIDATED:
        from propaq.circuits.adapters.validation import validate_cirq_gate

        validate_cirq_gate(type(gate), terms_fn, op, q_indices, width, rep)
        _VALIDATED.add(cache_key)

    return terms_fn(op, q_indices, width, rep)
