"""
Circuits in the Pauli representation.
"""

from typing import TYPE_CHECKING

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from propaq.circuits.adapters.gates import PAULI, gate_terms
from propaq.circuits.pauli.rotations import PauliRotation
from propaq.datatypes.pauli import PauliString

from ..abstract import AbstractCircuit

if TYPE_CHECKING:
    import cirq


class PauliCircuit(AbstractCircuit[PauliRotation]):
    """
    A circuit in the Pauli representation.

    The circuit is a list of layers. The gates of one layer can run in parallel.
    """

    @classmethod
    def from_generators_and_angles(
        cls,
        generators: list[PauliString],
        angles: list[float],
    ) -> "PauliCircuit":
        """
        Construct a circuit from lists of generators and angles.

        Args:
            generators: One `PauliString` for each rotation.
            angles: One angle in radians for each rotation.

        Returns:
            The circuit with one rotation for each generator.

        Raises:
            ValueError: If the two lists have different lengths.
        """
        if len(generators) != len(angles):
            raise ValueError("generators and angles must have equal length")
        rotations = [PauliRotation(gen, angle) for gen, angle in zip(generators, angles)]
        return cls(rotations)

    @classmethod
    def from_qiskit(cls, qc: QuantumCircuit) -> "PauliCircuit":
        """
        Construct a circuit from a Qiskit `QuantumCircuit`.

        The constructor converts the gates `xx_plus_yy`, `p`, `rz`, `rx`, `ry`, `rzz`,
        `rxx`, `ryy`, `rzx`, `cp`, `x`, and `swap` directly. The Qiskit transpiler
        decomposes any other gate into native gates. This works for all unitary gates,
        including a multi-qubit `UnitaryGate`. Each decomposition emits a
        `GateDecompositionWarning`, which Python ignores by default.

        Args:
            qc: The Qiskit circuit to convert.

        Returns:
            The converted circuit.

        Raises:
            ValueError: If the circuit has an unsupported operation.
        """
        n_qubits = qc.num_qubits

        def _mark_intermediate(rots: list[PauliRotation]) -> list[PauliRotation]:
            for i, rot in enumerate(rots):
                rot.is_intermediate = i < len(rots) - 1
            return rots

        all_layers: list[list[PauliRotation]] = []
        qiskit_gate_idx: int = 0

        for layer in circuit_to_dag(qc).layers():
            layer_rots: list[PauliRotation] = []
            for node in layer["graph"].topological_op_nodes():
                instr = node.op
                qargs = node.qargs

                if instr.name in ["measure", "barrier"]:
                    continue

                q_indices = [qc.find_bit(q).index for q in qargs]
                groups = gate_terms(instr, q_indices, n_qubits, PAULI)

                rots: list[PauliRotation] = []
                for group in groups:
                    group_rots = [PauliRotation(gen, float(angle)) for gen, angle in group]
                    _mark_intermediate(group_rots)
                    rots.extend(group_rots)
                for rot in rots:
                    rot.qiskit_gate_idx = qiskit_gate_idx
                layer_rots.extend(rots)
                qiskit_gate_idx += 1

            if layer_rots:
                all_layers.append(layer_rots)

        return cls(all_layers)

    @classmethod
    def from_cirq(cls, circuit: "cirq.Circuit") -> "PauliCircuit":
        """
        Construct a circuit from a Cirq `Circuit`.

        The constructor converts Z, X, Y, CZ, ZZ, XX, and YY power gates, `SWAP`, and
        `PhasedISwapPowGate` directly. The Cirq decomposition protocol converts any other
        unitary gate into native gates. Each decomposition emits a
        `GateDecompositionWarning`, which Python ignores by default.

        Install the optional `cirq` extra with `pip install propaq[cirq]`.

        Args:
            circuit: The Cirq circuit to convert. The sorted order of its qubits sets
                the qubit indices.

        Returns:
            The converted circuit.

        Raises:
            ImportError: If Cirq is not installed.
            ValueError: If the circuit has an unsupported operation.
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
        n_qubits = len(qubits)

        def _mark_intermediate(rots: list[PauliRotation]) -> list[PauliRotation]:
            for i, rot in enumerate(rots):
                rot.is_intermediate = i < len(rots) - 1
            return rots

        all_layers: list[list[PauliRotation]] = []
        gate_idx: int = 0

        for moment in circuit:
            layer_rots: list[PauliRotation] = []
            for op in moment.operations:
                q_indices = [qmap[q] for q in op.qubits]
                groups = cirq_gate_terms(op, q_indices, n_qubits, PAULI)

                rots: list[PauliRotation] = []
                for group in groups:
                    group_rots = [PauliRotation(gen, float(angle)) for gen, angle in group]
                    _mark_intermediate(group_rots)
                    rots.extend(group_rots)
                for rot in rots:
                    rot.qiskit_gate_idx = gate_idx
                layer_rots.extend(rots)
                gate_idx += 1

            if layer_rots:
                all_layers.append(layer_rots)

        return cls(all_layers)
