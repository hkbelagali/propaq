"""
Convert Qiskit instructions to generator rotations for every `from_qiskit` constructor.

The Qiskit transpiler decomposes a gate outside `NATIVE_GATES` into the gates of
`FALLBACK_BASIS`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Instruction
from qiskit.quantum_info import SparsePauliOp

from propaq.datatypes.majorana.termsum import MajoranaTermSum
from propaq.datatypes.majorana.termsum import _cp_terms as _majorana_cp_terms
from propaq.datatypes.majorana.termsum import _rz_terms as _majorana_rz_terms
from propaq.datatypes.majorana.termsum import _xx_plus_yy_terms as _majorana_xx_plus_yy_terms
from propaq.datatypes.pauli.termsum import PauliTermSum
from propaq.datatypes.pauli.termsum import _cp_terms as _pauli_cp_terms
from propaq.datatypes.pauli.termsum import _rz_terms as _pauli_rz_terms
from propaq.datatypes.pauli.termsum import _xx_plus_yy_terms as _pauli_xx_plus_yy_terms


class GateDecompositionWarning(UserWarning):
    """
    Warn that the transpiler decomposed a gate into native rotations.

    Python ignores this warning by default, because decomposition is normal behavior
    and can occur often. To show the warning, use the filter below.

    ```python
    warnings.filterwarnings("always", category=propaq.circuits.GateDecompositionWarning)
    ```
    """


warnings.filterwarnings("ignore", category=GateDecompositionWarning)

NATIVE_GATES = frozenset(
    {"xx_plus_yy", "p", "rz", "cp", "x", "swap", "rx", "ry", "rzz", "rxx", "ryy", "rzx"}
)
FALLBACK_BASIS = ["rz", "rx", "ry", "cp", "swap", "x", "xx_plus_yy"]
NON_UNITARY_OPS = frozenset(
    {"reset", "delay", "initialize", "if_else", "while_loop", "for_loop", "switch_case"}
)


@dataclass(frozen=True)
class _Rep:
    """
    The representation-specific helpers that `gate_terms` uses.

    Attributes:
        termsum_cls: The term sum class of the representation.
        rz_terms: The function that builds the terms of an RZ or phase gate.
        cp_terms: The function that builds the terms of a controlled-phase gate.
        xx_plus_yy_terms: The function that builds the terms of an XX+YY gate.
        qubits_in_width: The function that converts a system width to a number of
            qubits.
    """

    termsum_cls: type[PauliTermSum] | type[MajoranaTermSum]
    rz_terms: Callable[..., list[tuple[Any, Any]]]
    cp_terms: Callable[..., list[tuple[Any, Any]]]
    xx_plus_yy_terms: Callable[..., list[tuple[Any, Any]]]
    qubits_in_width: Callable[[int], int]


PAULI = _Rep(
    PauliTermSum, _pauli_rz_terms, _pauli_cp_terms, _pauli_xx_plus_yy_terms, lambda width: width
)
MAJORANA = _Rep(
    MajoranaTermSum,
    _majorana_rz_terms,
    _majorana_cp_terms,
    _majorana_xx_plus_yy_terms,
    lambda width: width // 2,
)


GateRep = _Rep
"""
The type of the `rep` argument of a custom `terms_fn`.

Use this name in type annotations. The attribute `termsum_cls` holds the term sum
class of the representation. The attributes `rz_terms`, `cp_terms`, and
`xx_plus_yy_terms` hold functions that build the terms of the native gates. The
function `qubits_in_width` converts a system width to a number of qubits.
"""


@cache
def _unit_pauli_term(
    termsum_cls: type[PauliTermSum] | type[MajoranaTermSum], label: str
) -> tuple[Any, float]:
    """
    Return the generator and unit coefficient of a weight-1 Pauli label.
    """
    term_sum = termsum_cls.from_sparse_pauli_op(SparsePauliOp(label))
    ((gen, coeff),) = term_sum.items()
    return gen, float(coeff.real)


def _unit_term(rep: _Rep, label: str) -> tuple[Any, float]:
    """
    Return the cached unit term of `label` in the term sum class of `rep`.
    """
    # The term sum classes are hashable. Mypy cannot see this for the native base classes.
    return _unit_pauli_term(rep.termsum_cls, label)  # type: ignore[arg-type]


def pauli_rotation_generator(rep: _Rep, label: str) -> tuple[Any, float]:
    """
    Build the generator and unit coefficient of an n-qubit Pauli label.

    Use this function in a custom `terms_fn` for `register_qiskit_gate` or
    `register_cirq_gate`. It supports the Pauli and Majorana representations.

    Args:
        rep: The representation of the generator. Pass the `rep` argument of
            `terms_fn`.
        label: An n-qubit Pauli label, such as `"XIZ"`.

    Returns:
        A pair `(generator, unit_coefficient)`. The second element is the
        coefficient of the generator for a unit rotation angle.
    """
    return _unit_term(rep, label)


def _single_pauli_terms(
    rep: _Rep, axis: str, angle: Any, qubit: int, width: int
) -> list[tuple[Any, Any]]:
    """
    Return the terms of a rotation about the X or Y axis of one qubit.
    """
    n_qubits = rep.qubits_in_width(width)
    label = ["I"] * n_qubits
    label[n_qubits - 1 - qubit] = axis
    gen, unit_coeff = _unit_term(rep, "".join(label))
    return [(gen, angle * unit_coeff)]


def _two_pauli_terms(
    rep: _Rep, axis_i: str, axis_j: str, angle: Any, i: int, j: int, width: int
) -> list[tuple[Any, Any]]:
    """
    Return the term of a two-qubit Pauli rotation, such as RZZ or RZX.
    """
    n_qubits = rep.qubits_in_width(width)
    label = ["I"] * n_qubits
    label[n_qubits - 1 - i] = axis_i
    label[n_qubits - 1 - j] = axis_j
    gen, unit_coeff = _unit_term(rep, "".join(label))
    return [(gen, angle * unit_coeff)]


_TWO_AXIS_GATES: dict[str, tuple[str, str]] = {
    "rzz": ("Z", "Z"),
    "rxx": ("X", "X"),
    "ryy": ("Y", "Y"),
    "rzx": ("Z", "X"),
}


def _is_negligible(x: Any) -> bool:
    return isinstance(x, int | float) and abs(x) <= 1e-14


_decompose_cache: dict[tuple, list[tuple[Instruction, list[int]]]] = {}


def _decompose(instr: Instruction) -> list[tuple[Instruction, list[int]]]:
    """
    Transpile one instruction into `FALLBACK_BASIS` with local qubit indices.
    """
    key = None
    cached = None
    try:
        # Custom instructions can share a name and parameters but have different
        # definitions. Only standard gate classes have a cacheable identity here.
        gate_class = instr.base_class
        if not instr.mutable and gate_class.__module__.startswith(
            "qiskit.circuit.library.standard_gates."
        ):
            key = (gate_class, instr.name, instr.num_qubits, tuple(instr.params))
            cached = _decompose_cache.get(key)
    except TypeError:
        key = None
        cached = None
    if cached is not None:
        return cached

    probe = QuantumCircuit(instr.num_qubits)
    probe.append(instr, range(instr.num_qubits))
    transpiled = transpile(probe, basis_gates=FALLBACK_BASIS, optimization_level=1)
    ops = [
        (node.operation, [transpiled.find_bit(q).index for q in node.qubits])
        for node in transpiled.data
        if node.operation.name != "barrier"
    ]
    warnings.warn(
        f"propaq: gate {instr.name!r} is not natively supported and was decomposed into "
        f"{len(ops)} native rotation(s) via Qiskit transpilation. This can be expensive to "
        "repeat inside a hot loop or a surrogate build.",
        GateDecompositionWarning,
        stacklevel=5,
    )
    if key is not None:
        _decompose_cache[key] = ops
    return ops


def gate_terms(
    instr: Instruction, q_indices: list[int], width: int, rep: _Rep
) -> list[list[tuple[Any, Any]]]:
    """
    Return the ordered groups of generators and angles for one Qiskit instruction.

    An angle can be a number or a Qiskit `ParameterExpression`.

    Args:
        instr: The Qiskit instruction.
        q_indices: The qubit indices that the instruction acts on.
        width: The system width in qubits or modes.
        rep: The target representation.

    Raises:
        ValueError: If the instruction is not unitary.
    """
    name = instr.name

    if name in NON_UNITARY_OPS:
        raise ValueError(f"Unsupported non-unitary operation {name!r} in Qiskit circuit.")

    from propaq.circuits.adapters.registry import _dispatch_qiskit

    registered = _dispatch_qiskit(name, instr, q_indices, width, rep)
    if registered is not None:
        return registered

    return _dispatch_native(instr, q_indices, width, rep)


def _dispatch_native(
    instr: Instruction, q_indices: list[int], width: int, rep: _Rep
) -> list[list[tuple[Any, Any]]]:
    """
    Return the generator groups from the native gates or the Qiskit transpiler.

    This function does not read the registry of custom gates. An angle can be a number
    or a Qiskit `ParameterExpression`.

    Raises:
        ValueError: If a gate has the wrong number of qubits.
    """
    name = instr.name

    if name == "xx_plus_yy":
        if len(q_indices) != 2:
            raise ValueError("xx_plus_yy gate must have exactly 2 qubits.")
        i, j = q_indices
        beta = instr.params[1] if len(instr.params) > 1 else 0.0
        skip_beta = _is_negligible(beta)
        terms: list[tuple[Any, Any]] = []
        if not skip_beta:
            terms.extend(rep.rz_terms(-beta, j, width))
        terms.extend(rep.xx_plus_yy_terms(instr.params[0], i, j, width))
        if not skip_beta:
            terms.extend(rep.rz_terms(beta, j, width))
        return [terms]

    if name in ("p", "rz"):
        if len(q_indices) != 1:
            raise ValueError(f"{name} gate must have exactly 1 qubit.")
        return [rep.rz_terms(instr.params[0], q_indices[0], width)]

    if name == "cp":
        if len(q_indices) != 2:
            raise ValueError("cp gate must have exactly 2 qubits.")
        i, j = q_indices
        return [rep.cp_terms(instr.params[0], i, j, width)]

    if name == "swap":
        if len(q_indices) != 2:
            raise ValueError("swap gate must have exactly 2 qubits.")
        swap_sum = rep.termsum_cls.from_swap(instr, q_indices, width)
        return [[(gen, coeff.real) for gen, coeff in swap_sum.items()]]

    if name == "x":
        if len(q_indices) != 1:
            raise ValueError("x gate must have exactly 1 qubit.")
        x_sum = rep.termsum_cls.from_x(instr, q_indices, width)
        return [[(gen, coeff.real) for gen, coeff in x_sum.items()]]

    if name == "rx":
        if len(q_indices) != 1:
            raise ValueError("rx gate must have exactly 1 qubit.")
        return [_single_pauli_terms(rep, "X", instr.params[0], q_indices[0], width)]

    if name == "ry":
        if len(q_indices) != 1:
            raise ValueError("ry gate must have exactly 1 qubit.")
        return [_single_pauli_terms(rep, "Y", instr.params[0], q_indices[0], width)]

    if name in _TWO_AXIS_GATES:
        if len(q_indices) != 2:
            raise ValueError(f"{name} gate must have exactly 2 qubits.")
        axis_i, axis_j = _TWO_AXIS_GATES[name]
        i, j = q_indices
        return [_two_pauli_terms(rep, axis_i, axis_j, instr.params[0], i, j, width)]

    groups = []
    for sub_instr, local_indices in _decompose(instr):
        global_indices = [q_indices[i] for i in local_indices]
        groups.extend(_dispatch_native(sub_instr, global_indices, width, rep))
    return groups
