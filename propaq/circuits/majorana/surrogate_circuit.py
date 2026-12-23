"""
Surrogate circuits in the Majorana representation.
"""

from typing import TYPE_CHECKING

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from propaq.circuits.adapters.cirq_symbolic import ParamIndexPool as _CirqParamIndexPool
from propaq.circuits.adapters.cirq_symbolic import (
    expand_affine_rotation as _cirq_expand_affine_rotation,
)
from propaq.circuits.adapters.gates import MAJORANA, gate_terms
from propaq.circuits.adapters.qiskit_symbolic import (
    ParamIndexPool,
    expand_affine_rotation,
)
from propaq.circuits.majorana.rotations import SurrogateMajoranaRotation

from ...datatypes import MajoranaMonomial
from ..abstract import AbstractSurrogateCircuit
from .circuit import MajoranaCircuit

if TYPE_CHECKING:
    import cirq


class SurrogateMajoranaCircuit(AbstractSurrogateCircuit[SurrogateMajoranaRotation]):
    """
    A Majorana circuit whose gates carry symbolic parameter indices.

    Pass the circuit to `MajoranaSurrogatePropagator.build` to compile a
    `MajoranaSurrogateModel`. The user assigns the `param_index` integers. At evaluation
    time, element `i` of the parameter vector is the angle of index `i`. Rotations
    with the same index share one parameter.
    """

    def __init__(self, layers: list[list[SurrogateMajoranaRotation]], n_modes: int) -> None:
        """
        Construct a circuit from layers of surrogate rotations.

        Args:
            layers: The layers, in application order.
            n_modes: The number of Majorana modes in the circuit.
        """
        super().__init__(layers)
        self.n_modes = n_modes

    @classmethod
    def from_majorana_circuit(
        cls,
        circuit: MajoranaCircuit,
        param_indices: list[int | None],
    ) -> "SurrogateMajoranaCircuit":
        """
        Construct a surrogate circuit from a `MajoranaCircuit` and parameter indices.

        Args:
            circuit: The source circuit.
            param_indices: One entry for each rotation in `circuit.rotations`. An
                integer assigns a symbolic index. None keeps the angle of the rotation.

        Returns:
            A surrogate circuit with the same layers.

        Raises:
            ValueError: If the number of indices does not match the number of rotations.
        """
        rotations = circuit.rotations
        if len(param_indices) != len(rotations):
            raise ValueError(
                f"param_indices length ({len(param_indices)}) must match "
                f"circuit.rotations length ({len(rotations)})"
            )
        flat_idx = 0
        new_layers: list[list[SurrogateMajoranaRotation]] = []
        for layer in circuit.layers:
            new_layer: list[SurrogateMajoranaRotation] = []
            for rot in layer:
                idx = param_indices[flat_idx]
                new_layer.append(
                    SurrogateMajoranaRotation(
                        generator=rot.generator,
                        param_index=idx,
                        angle=None if idx is not None else rot.angle,
                        is_intermediate=rot.is_intermediate,
                        qiskit_gate_idx=rot.qiskit_gate_idx,
                    )
                )
                flat_idx += 1
            new_layers.append(new_layer)
        return cls(new_layers, circuit.n_modes)

    @classmethod
    def from_generators_and_param_indices(
        cls,
        generators: list[MajoranaMonomial],
        param_indices: list[int],
        n_modes: int,
    ) -> "SurrogateMajoranaCircuit":
        """
        Construct a surrogate circuit from generators and parameter indices.

        Args:
            generators: One Majorana monomial for each gate.
            param_indices: One symbolic parameter index for each gate.
            n_modes: The number of Majorana modes in the system.

        Returns:
            A surrogate circuit with one gate in each layer.

        Raises:
            ValueError: If the two lists have different lengths.
        """
        if len(generators) != len(param_indices):
            raise ValueError("generators and param_indices must have equal length")
        layers = [
            [SurrogateMajoranaRotation(gen, idx)] for gen, idx in zip(generators, param_indices)
        ]
        return cls(layers, n_modes)

    @classmethod
    def from_qiskit(cls, qc: QuantumCircuit, n_modes: int) -> "SurrogateMajoranaCircuit":
        """
        Construct a surrogate circuit from a parameterized Qiskit `QuantumCircuit`.

        An angle can be any affine combination of Qiskit `Parameter` objects.
        An example is `2*theta + phi + 1`. A decomposed gate must keep each free
        parameter affine.

        The constructor converts the gates `xx_plus_yy`, `p`, `rz`, `rx`, `ry`, `rzz`,
        `rxx`, `ryy`, `rzx`, `cp`, `x`, and `swap` directly. The Qiskit transpiler
        decomposes any other gate into native gates. This works for all unitary gates,
        including a multi-qubit `UnitaryGate`. Each decomposition emits a
        `GateDecompositionWarning`, which Python ignores by default.

        Args:
            qc: The Qiskit circuit to convert.
            n_modes: The number of Majorana modes in the system.

        Returns:
            The converted circuit. `parameter_sources` and `qiskit_parameters` record
            how to bind parameter values to the `param_index` slots.

        Raises:
            ValueError: If an angle is not affine or an operation is not supported.
        """
        pool = ParamIndexPool()

        def _mark_intermediate(
            rots: list[SurrogateMajoranaRotation],
        ) -> list[SurrogateMajoranaRotation]:
            for i, rot in enumerate(rots):
                rot.is_intermediate = i < len(rots) - 1
            return rots

        all_layers: list[list[SurrogateMajoranaRotation]] = []
        qiskit_gate_idx: int = 0

        for layer in circuit_to_dag(qc).layers():
            layer_rots: list[SurrogateMajoranaRotation] = []
            for node in layer["graph"].topological_op_nodes():
                instr = node.op
                qargs = node.qargs

                if instr.name in ["measure", "barrier"]:
                    continue

                q_indices = [qc.find_bit(q).index for q in qargs]
                groups = gate_terms(instr, q_indices, n_modes, MAJORANA)

                rots: list[SurrogateMajoranaRotation] = []
                for group in groups:
                    group_rots: list[SurrogateMajoranaRotation] = []
                    for gen, angle in group:
                        group_rots.extend(
                            expand_affine_rotation(
                                gen, angle, pool, SurrogateMajoranaRotation, None
                            )
                        )
                    _mark_intermediate(group_rots)
                    rots.extend(group_rots)
                for rot in rots:
                    rot.qiskit_gate_idx = qiskit_gate_idx
                layer_rots.extend(rots)
                qiskit_gate_idx += 1

            if layer_rots:
                all_layers.append(layer_rots)

        circ = cls(all_layers, n_modes)
        circ.parameter_sources = pool.sources
        circ.qiskit_parameters = pool.parameters
        return circ

    @classmethod
    def from_cirq(cls, circuit: "cirq.Circuit", n_modes: int) -> "SurrogateMajoranaCircuit":
        """
        Construct a surrogate circuit from a parameterized Cirq `Circuit`.

        An angle can be any affine combination of SymPy symbols.
        An example is `2*theta + phi + 1`. A decomposed gate must keep each free
        parameter affine.

        The constructor converts Z, X, Y, CZ, ZZ, XX, and YY power gates, `SWAP`, and
        `PhasedISwapPowGate` directly. The Cirq decomposition protocol converts any other
        unitary gate into native gates. Each decomposition emits a
        `GateDecompositionWarning`, which Python ignores by default.

        Install the optional `cirq` extra with `pip install propaq[cirq]`.

        Args:
            circuit: The Cirq circuit to convert. The sorted order of its qubits sets
                the qubit indices.
            n_modes: The number of Majorana modes in the system.

        Returns:
            The converted circuit. `parameter_sources` and `qiskit_parameters` record
            how to bind parameter values to the `param_index` slots.

        Raises:
            ImportError: If Cirq is not installed.
            ValueError: If an angle is not affine or an operation is not supported.
        """
        try:
            import cirq  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Cirq support requires the optional 'cirq' extra: pip install propaq[cirq]"
            ) from exc

        from propaq.circuits.adapters.cirq import cirq_gate_terms

        qubits = sorted(circuit.all_qubits())
        qmap = {q: i for i, q in enumerate(qubits)}
        pool = _CirqParamIndexPool()

        def _mark_intermediate(
            rots: list[SurrogateMajoranaRotation],
        ) -> list[SurrogateMajoranaRotation]:
            for i, rot in enumerate(rots):
                rot.is_intermediate = i < len(rots) - 1
            return rots

        all_layers: list[list[SurrogateMajoranaRotation]] = []
        gate_idx: int = 0

        for moment in circuit:
            layer_rots: list[SurrogateMajoranaRotation] = []
            for op in moment.operations:
                q_indices = [qmap[q] for q in op.qubits]
                groups = cirq_gate_terms(op, q_indices, n_modes, MAJORANA)

                rots: list[SurrogateMajoranaRotation] = []
                for group in groups:
                    group_rots: list[SurrogateMajoranaRotation] = []
                    for gen, angle in group:
                        group_rots.extend(
                            _cirq_expand_affine_rotation(
                                gen, angle, pool, SurrogateMajoranaRotation, None
                            )
                        )
                    _mark_intermediate(group_rots)
                    rots.extend(group_rots)
                for rot in rots:
                    rot.qiskit_gate_idx = gate_idx
                layer_rots.extend(rots)
                gate_idx += 1

            if layer_rots:
                all_layers.append(layer_rots)

        circ = cls(all_layers, n_modes)
        circ.parameter_sources = pool.sources
        circ.qiskit_parameters = pool.parameters
        return circ
