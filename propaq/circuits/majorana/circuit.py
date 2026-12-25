"""
Circuits in the Majorana representation.
"""

from typing import TYPE_CHECKING

import numpy as np
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from propaq.circuits.adapters.ffsim import (
    diag_coulomb_generators,
    orbital_rotation_generators,
    uccsd_generator_terms,
)
from propaq.circuits.adapters.gates import MAJORANA, gate_terms
from propaq.circuits.majorana.rotations import MajoranaRotation

from ...datatypes import MajoranaMonomial
from .._utils import compound_gate_reversed as _compound_gate_reversed
from ..abstract import AbstractCircuit

if TYPE_CHECKING:
    import cirq
    import ffsim


class MajoranaCircuit(AbstractCircuit[MajoranaRotation]):
    """
    A circuit in the Majorana representation.

    The circuit is a list of layers. The gates of one layer can run in parallel.
    """

    n_modes: int
    """
    The number of Majorana modes in the circuit.
    """

    def __init__(
        self,
        rotations_or_layers: list[MajoranaRotation] | list[list[MajoranaRotation]],
        n_modes: int,
    ) -> None:
        """
        Construct a circuit from rotations or from layers of rotations.

        Args:
            rotations_or_layers: A flat list of rotations, or a list of layers. Each
                rotation of a flat list becomes its own layer.
            n_modes: The number of Majorana modes in the circuit.
        """
        super().__init__(rotations_or_layers)
        self.n_modes = n_modes

    @classmethod
    def from_generators_and_angles(
        cls,
        generators: list[MajoranaMonomial],
        angles: list[float],
        n_modes: int,
    ) -> "MajoranaCircuit":
        """
        Construct a circuit from lists of generators and angles.

        Args:
            generators: One `MajoranaMonomial` for each rotation.
            angles: One angle in radians for each rotation.
            n_modes: The number of Majorana modes in the system.

        Returns:
            The circuit with one rotation for each generator.

        Raises:
            ValueError: If the two lists have different lengths.
        """
        if len(generators) != len(angles):
            raise ValueError("generators and angles must have equal length")
        rotations = [MajoranaRotation(gen, angle) for gen, angle in zip(generators, angles)]
        return cls(rotations, n_modes)

    @classmethod
    def from_qiskit(cls, qc: QuantumCircuit, n_modes: int) -> "MajoranaCircuit":
        """
        Construct a circuit from a Qiskit `QuantumCircuit`.

        The constructor converts the gates `xx_plus_yy`, `p`, `rz`, `rx`, `ry`, `rzz`,
        `rxx`, `ryy`, `rzx`, `cp`, `x`, and `swap` directly. The Qiskit transpiler
        decomposes any other gate into native gates. This works for all unitary gates,
        including a multi-qubit `UnitaryGate`. Each decomposition emits a
        `GateDecompositionWarning`, which Python ignores by default.

        Args:
            qc: The Qiskit circuit to convert.
            n_modes: The number of Majorana modes in the system.

        Returns:
            The converted circuit.

        Raises:
            ValueError: If the circuit has an unsupported operation.
        """

        def _mark_intermediate(rots: list[MajoranaRotation]) -> list[MajoranaRotation]:
            for i, rot in enumerate(rots):
                rot.is_intermediate = i < len(rots) - 1
            return rots

        all_layers: list[list[MajoranaRotation]] = []
        qiskit_gate_idx: int = 0

        for layer in circuit_to_dag(qc).layers():
            layer_rots: list[MajoranaRotation] = []
            for node in layer["graph"].topological_op_nodes():
                instr = node.op
                qargs = node.qargs

                if instr.name in ["measure", "barrier"]:
                    continue

                q_indices = [qc.find_bit(q).index for q in qargs]
                groups = gate_terms(instr, q_indices, n_modes, MAJORANA)

                rots: list[MajoranaRotation] = []
                for group in groups:
                    group_rots = [MajoranaRotation(gen, float(angle)) for gen, angle in group]
                    _mark_intermediate(group_rots)
                    rots.extend(group_rots)
                for rot in rots:
                    rot.qiskit_gate_idx = qiskit_gate_idx
                layer_rots.extend(rots)
                qiskit_gate_idx += 1

            if layer_rots:
                all_layers.append(layer_rots)

        mc = cls(all_layers, n_modes)
        return mc

    @classmethod
    def from_cirq(cls, circuit: "cirq.Circuit", n_modes: int) -> "MajoranaCircuit":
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
            n_modes: The number of Majorana modes in the system.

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

        def _mark_intermediate(rots: list[MajoranaRotation]) -> list[MajoranaRotation]:
            for i, rot in enumerate(rots):
                rot.is_intermediate = i < len(rots) - 1
            return rots

        all_layers: list[list[MajoranaRotation]] = []
        gate_idx: int = 0

        for moment in circuit:
            layer_rots: list[MajoranaRotation] = []
            for op in moment.operations:
                q_indices = [qmap[q] for q in op.qubits]
                groups = cirq_gate_terms(op, q_indices, n_modes, MAJORANA)

                rots: list[MajoranaRotation] = []
                for group in groups:
                    group_rots = [MajoranaRotation(gen, float(angle)) for gen, angle in group]
                    _mark_intermediate(group_rots)
                    rots.extend(group_rots)
                for rot in rots:
                    rot.qiskit_gate_idx = gate_idx
                layer_rots.extend(rots)
                gate_idx += 1

            if layer_rots:
                all_layers.append(layer_rots)

        mc = cls(all_layers, n_modes)
        return mc

    @classmethod
    def from_ffsim_orbital_rotation(
        cls,
        mat: "np.ndarray | tuple[np.ndarray | None, np.ndarray | None]",
        norb: int,
        n_modes: int,
    ) -> "MajoranaCircuit":
        """
        Construct a circuit from an ffsim orbital rotation.

        The circuit matches `ffsim.apply_orbital_rotation`.
        Install the optional `ffsim` extra with `pip install propaq[ffsim]`.

        Args:
            mat: The unitary orbital rotation matrix, or a pair of matrices for the
                alpha and beta spin sectors. None leaves a spin sector unchanged.
            norb: The number of spatial orbitals.
            n_modes: The number of Majorana modes, which is `4 * norb` for a spinful
                system.

        Returns:
            The circuit that applies the orbital rotation.

        Raises:
            ImportError: If ffsim is not installed.
        """
        mat_a, mat_b = mat if isinstance(mat, tuple) else (mat, mat)

        terms: list[tuple[MajoranaMonomial, float]] = []
        if mat_a is not None:
            terms.extend(orbital_rotation_generators(mat_a, n_modes, mode_offset=0))
        if mat_b is not None:
            terms.extend(orbital_rotation_generators(mat_b, n_modes, mode_offset=norb))

        generators = [gen for gen, _ in terms]
        angles = [angle for _, angle in terms]
        return cls.from_generators_and_angles(generators, angles, n_modes)

    @classmethod
    def from_ffsim_diag_coulomb_evolution(
        cls,
        mat: "np.ndarray | tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]",
        time: float,
        norb: int,
        n_modes: int,
        orbital_rotation: "np.ndarray | tuple[np.ndarray | None, np.ndarray | None] | None" = None,
    ) -> "MajoranaCircuit":
        """
        Construct a circuit from an ffsim diagonal Coulomb evolution.

        The circuit matches `ffsim.apply_diag_coulomb_evolution`.
        Install the optional `ffsim` extra with `pip install propaq[ffsim]`.

        Args:
            mat: The diagonal Coulomb matrix, or a triple of matrices for the
                alpha-alpha, alpha-beta, and beta-beta interactions. None omits an
                interaction.
            time: The evolution time.
            norb: The number of spatial orbitals.
            n_modes: The number of Majorana modes, which is `4 * norb` for a spinful
                system.
            orbital_rotation: An optional orbital rotation of the evolution. It has
                the same form as `mat` in `from_ffsim_orbital_rotation`.

        Returns:
            The circuit that applies the evolution.
        """
        mat_aa, mat_ab, mat_bb = mat if isinstance(mat, tuple) else (mat, mat, mat)

        rot_a = rot_b = None
        if orbital_rotation is not None:
            rot_a, rot_b = (
                orbital_rotation
                if isinstance(orbital_rotation, tuple)
                else (orbital_rotation, orbital_rotation)
            )

        terms: list[tuple[MajoranaMonomial, float]] = []
        if rot_a is not None:
            terms.extend(orbital_rotation_generators(rot_a.conj().T, n_modes, mode_offset=0))
        if rot_b is not None:
            terms.extend(orbital_rotation_generators(rot_b.conj().T, n_modes, mode_offset=norb))

        terms.extend(diag_coulomb_generators(mat_aa, mat_ab, mat_bb, time, norb, n_modes))

        if rot_a is not None:
            terms.extend(orbital_rotation_generators(rot_a, n_modes, mode_offset=0))
        if rot_b is not None:
            terms.extend(orbital_rotation_generators(rot_b, n_modes, mode_offset=norb))

        generators = [gen for gen, _ in terms]
        angles = [angle for _, angle in terms]
        return cls.from_generators_and_angles(generators, angles, n_modes)

    @classmethod
    def from_ffsim_ucj(cls, op: "ffsim.UCJOpSpinBalanced", n_modes: int) -> "MajoranaCircuit":
        """
        Construct a circuit from an ffsim spin-balanced UCJ operator.

        Args:
            op: The `UCJOpSpinBalanced` to convert.
            n_modes: The number of Majorana modes, which is `4 * op.norb`.

        Returns:
            The circuit that applies the UCJ operator.
        """
        norb = op.norb
        terms: list[tuple[MajoranaMonomial, float]] = []
        for k in range(op.n_reps):
            mat_aa, mat_ab = op.diag_coulomb_mats[k]
            rot = op.orbital_rotations[k]
            for offset in (0, norb):
                terms.extend(orbital_rotation_generators(rot.conj().T, n_modes, mode_offset=offset))
            terms.extend(diag_coulomb_generators(mat_aa, mat_ab, mat_aa, -1.0, norb, n_modes))
            for offset in (0, norb):
                terms.extend(orbital_rotation_generators(rot, n_modes, mode_offset=offset))

        if op.final_orbital_rotation is not None:
            for offset in (0, norb):
                terms.extend(
                    orbital_rotation_generators(
                        op.final_orbital_rotation, n_modes, mode_offset=offset
                    )
                )

        generators = [gen for gen, _ in terms]
        angles = [angle for _, angle in terms]
        return cls.from_generators_and_angles(generators, angles, n_modes)

    @classmethod
    def from_ffsim_uccsd(cls, op: "ffsim.UCCSDOpRestricted", n_modes: int) -> "MajoranaCircuit":
        """
        Construct a circuit from an ffsim restricted UCCSD operator.

        The circuit is one first-order Trotter step of the generator `T - T^dagger`. It
        approximates the UCCSD operator.

        Args:
            op: The `UCCSDOpRestricted` or `UCCSDOpRestrictedReal` to convert.
            n_modes: The number of Majorana modes, which is `4 * norb`.

        Returns:
            The circuit that applies one Trotter step.
        """
        terms = list(uccsd_generator_terms(op.t1, op.t2, n_modes))

        if op.final_orbital_rotation is not None:
            norb = op.t1.shape[0] + op.t1.shape[1]
            for offset in (0, norb):
                terms.extend(
                    orbital_rotation_generators(
                        op.final_orbital_rotation, n_modes, mode_offset=offset
                    )
                )

        generators = [gen for gen, _ in terms]
        angles = [angle for _, angle in terms]
        return cls.from_generators_and_angles(generators, angles, n_modes)

    def inverse(self) -> "MajoranaCircuit":
        """
        Return a new circuit with reversed layers and negated angles.
        """
        reversed_layers = [_compound_gate_reversed(layer) for layer in reversed(self._layers)]
        return MajoranaCircuit(reversed_layers, self.n_modes)
