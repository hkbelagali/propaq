"""Framework gates lower directly to public basis rotations."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

from propaq.bases import Majorana, Pauli
from propaq.basis import Basis
from propaq.circuits.circuit import Circuit, Parameter, Rotation


class GateAdapter(Protocol):
    """Signature of the optional ``lower_<framework>_gate`` hook of a basis.

    A `Basis` subclass defines ``lower_qiskit_gate`` or ``lower_cirq_gate`` as a
    class method or static method with this signature. The hook is optional by
    design. `Pauli` and `Majorana` have built-in lowering. Another basis needs the
    hook only for circuits of that framework. A missing hook raises
    `NotImplementedError` when the framework circuit is lowered.
    """

    def __call__(
        self, instruction: Any, indices: Sequence[int], *, n_units: int
    ) -> Iterable[Iterable[Rotation | tuple[Basis, float]]]:
        """Return the groups of rotations that implement one framework gate.

        Args:
            instruction: The framework gate.
            indices: The unit indices that the gate acts on.
            n_units: The number of units in the circuit.
        """
        ...


@dataclass(frozen=True)
class _Framework:
    """How to read one circuit framework, with lazy optional imports."""

    #: Returns the unit count and, for each layer, the (gate, unit indices) pairs.
    read_layers: Callable[[Any], tuple[int, list[list[tuple[Any, list[int]]]]]]
    #: Returns the symbolic helpers `ParamIndexPool` and `expand_affine_rotation`.
    symbolic_helpers: Callable[[], tuple[Any, Any]]
    #: Returns the function that decomposes a gate into native generator terms.
    gate_terms: Callable[[], Callable[..., Any]]


def _read_qiskit_layers(source: Any) -> tuple[int, list[list[tuple[Any, list[int]]]]]:
    from qiskit.converters import circuit_to_dag

    layers = [
        [
            (node.op, [source.find_bit(q).index for q in node.qargs])
            for node in layer["graph"].topological_op_nodes()
            if node.op.name not in {"measure", "barrier"}
        ]
        for layer in circuit_to_dag(source).layers()
    ]
    return source.num_qubits, layers


def _qiskit_symbolic_helpers() -> tuple[Any, Any]:
    from propaq.circuits.adapters.qiskit_symbolic import ParamIndexPool, expand_affine_rotation

    return ParamIndexPool, expand_affine_rotation


def _qiskit_gate_terms() -> Callable[..., Any]:
    from propaq.circuits.adapters.gates import gate_terms

    return gate_terms


def _read_cirq_layers(source: Any) -> tuple[int, list[list[tuple[Any, list[int]]]]]:
    qubits = sorted(source.all_qubits())
    indices = {q: i for i, q in enumerate(qubits)}
    layers = [
        [(op, [indices[q] for q in op.qubits]) for op in moment.operations] for moment in source
    ]
    return len(qubits), layers


def _cirq_symbolic_helpers() -> tuple[Any, Any]:
    from propaq.circuits.adapters.cirq_symbolic import ParamIndexPool, expand_affine_rotation

    return ParamIndexPool, expand_affine_rotation


def _cirq_gate_terms() -> Callable[..., Any]:
    from propaq.circuits.adapters.cirq import cirq_gate_terms

    return cirq_gate_terms


_FRAMEWORKS: dict[str, _Framework] = {
    "qiskit": _Framework(_read_qiskit_layers, _qiskit_symbolic_helpers, _qiskit_gate_terms),
    "cirq": _Framework(_read_cirq_layers, _cirq_symbolic_helpers, _cirq_gate_terms),
}


def _builtin_terms(
    basis: type[Basis],
    framework: str,
    instruction: Any,
    indices: Sequence[int],
    n_units: int,
) -> list[list[tuple[Basis, float]]]:
    """Decompose one gate with the built-in lowering of `Pauli` or `Majorana`.

    Raises:
        NotImplementedError: If `basis` is neither of them and defines no
            ``lower_<framework>_gate`` hook.
    """
    from propaq.circuits.adapters.gates import MAJORANA, PAULI

    if issubclass(basis, Pauli):
        rep, width = PAULI, n_units

        def convert(generator: Any) -> int:
            return sum(
                (((int(generator.x) >> i) & 1) << (2 * i))
                | (((int(generator.z) >> i) & 1) << (2 * i + 1))
                for i in range(n_units)
            )
    elif issubclass(basis, Majorana):
        rep, width = MAJORANA, 2 * n_units

        def convert(generator: Any) -> int:
            return int(generator.modes)
    else:
        raise NotImplementedError(f"this basis needs a lower_{framework}_gate adapter")
    gate_terms = _FRAMEWORKS[framework].gate_terms()
    return [
        [(basis(convert(generator), n_units=n_units), angle) for generator, angle in group]
        for group in gate_terms(instruction, indices, width, rep)
    ]


def lower_framework(
    source: Any, basis: type[Basis], framework: str, *, symbolic: bool = False
) -> Circuit:
    """Lower a framework circuit to public basis rotations.

    A basis hook ``lower_<framework>_gate`` (see `GateAdapter`) takes precedence over
    the built-in lowering. The built-in decomposition and the affine binding helpers
    are shared by every basis.

    Args:
        source: A Qiskit or Cirq circuit.
        basis: The basis class of the generators.
        framework: The name of the framework, ``"qiskit"`` or ``"cirq"``.
        symbolic: Whether to keep affine parameter expressions as symbolic angles.

    Returns:
        The lowered `Circuit`. A symbolic lowering fills its parameter bindings.

    Raises:
        ValueError: If `framework` is not supported.
        NotImplementedError: If `basis` has no lowering for the framework.
    """
    try:
        spec = _FRAMEWORKS[framework]
    except KeyError:
        supported = ", ".join(sorted(_FRAMEWORKS))
        raise ValueError(f"unknown framework {framework!r}, expected one of: {supported}") from None
    n_units, layers = spec.read_layers(source)
    param_index_pool, expand_affine_rotation = spec.symbolic_helpers()
    adapter: GateAdapter | None = getattr(basis, f"lower_{framework}_gate", None)
    pool = param_index_pool()
    output = []
    gate_index = 0
    for layer in layers:
        rotations: list[Rotation] = []
        for instruction, indices in layer:
            groups = (
                adapter(instruction, indices, n_units=n_units)
                if adapter is not None
                else _builtin_terms(basis, framework, instruction, indices, n_units)
            )
            for group in groups:
                for item in group:
                    angle: Any
                    phase: complex
                    if isinstance(item, Rotation):
                        generator, angle, phase = item.generator, item.angle, item.generator_phase
                    else:
                        generator, angle = item
                        phase = 1
                    if symbolic:
                        values = expand_affine_rotation(
                            generator, angle, pool, SimpleNamespace, gate_index
                        )
                        rotations.extend(
                            Rotation(
                                value.generator,
                                Parameter(value.param_index)
                                if value.param_index is not None
                                else value.angle,
                                gate_index,
                                phase,
                            )
                            for value in values
                        )
                    else:
                        rotations.append(Rotation(generator, float(angle), gate_index, phase))
            gate_index += 1
        if rotations:
            output.append(rotations)
    result = Circuit(output)
    if symbolic:
        result.parameter_sources = tuple(pool.sources)
        result.qiskit_parameters = pool.parameters
    return result
