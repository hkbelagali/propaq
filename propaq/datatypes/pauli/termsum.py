"""
Sums of Pauli terms.
"""

import math
from typing import Any, Generic, TypeGuard, TypeVar

from qiskit.circuit import Instruction
from qiskit.quantum_info import SparsePauliOp

from propaq._rust_core import PauliTermSum as _RustPauliTermSum
from propaq.datatypes.pauli import PauliString

from ..abstract import BitMask

T = TypeVar("T")


def _xx_plus_yy_terms(theta, i: int, j: int, n_modes: int) -> list[tuple[PauliString, Any]]:
    """
    Return the generators and coefficients of an XX+YY gate.

    The angle can be a number or a Qiskit `ParameterExpression`.
    """
    factor = theta / 2.0
    xy_bits = BitMask((1 << i) | (1 << j))
    return [
        (PauliString(xy_bits, BitMask(0), n_modes), factor),  # XX
        (PauliString(xy_bits, xy_bits, n_modes), factor),  # YY
    ]


def _rz_terms(angle, q: int, n_modes: int) -> list[tuple[PauliString, Any]]:
    """
    Return the generators and coefficients of a Z rotation.

    The angle can be a number or a Qiskit `ParameterExpression`.
    """
    return [(PauliString(BitMask(0), BitMask(1 << q), n_modes), angle)]


def _cp_terms(phi, i: int, j: int, n_modes: int) -> list[tuple[PauliString, Any]]:
    """
    Return the generators and coefficients of a controlled-phase gate.

    The angle can be a number or a Qiskit `ParameterExpression`.
    """
    z_i = BitMask(1 << i)
    z_j = BitMask(1 << j)
    z_ij = BitMask(z_i | z_j)
    return [
        (PauliString(BitMask(0), z_i, n_modes), phi / 2),
        (PauliString(BitMask(0), z_j, n_modes), phi / 2),
        (PauliString(BitMask(0), z_ij, n_modes), -phi / 2),
    ]


def is_pauli_term_sum(obj: object) -> "TypeGuard[PauliTermSum[Any]]":
    """
    Return whether an object is a `PauliTermSum` or a bare Rust instance of it.

    Args:
        obj: The object to test.
    """
    return isinstance(obj, _RustPauliTermSum)


class PauliTermSum(_RustPauliTermSum, Generic[T]):
    r"""
    A sum of Pauli terms.

    ```math
    \sum_i c_i P_i
    ```

    The Rust backend stores the terms. This class adds Python constructors and
    conversions.
    """

    @classmethod
    def from_xx_plus_yy(
        cls: "type[PauliTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "PauliTermSum[PauliString]":
        """
        Construct the generator of an XX+YY gate on two qubits.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of qubits in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        i, j = q_indices
        theta = float(instr.params[0])

        term_sum = cls()
        for gen, coeff in _xx_plus_yy_terms(theta, i, j, n_modes):
            term_sum.add(gen, coeff)
        return term_sum

    @classmethod
    def from_phase(
        cls: "type[PauliTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "PauliTermSum[PauliString]":
        """
        Construct the generator of a phase gate on one qubit.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of qubits in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        q = q_indices[0]
        angle = float(instr.params[0])

        term_sum = cls()
        for gen, coeff in _rz_terms(angle, q, n_modes):
            term_sum.add(gen, coeff)
        return term_sum

    @classmethod
    def from_rz_angle(
        cls: "type[PauliTermSum[Any]]", q: int, angle: float, n_modes: int
    ) -> "PauliTermSum[PauliString]":
        """
        Construct the generator of an RZ rotation from its angle.

        Args:
            q: The index of the qubit that the gate acts on.
            angle: The rotation angle in radians.
            n_modes: The total number of qubits in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        term_sum = cls()
        for gen, coeff in _rz_terms(angle, q, n_modes):
            term_sum.add(gen, coeff)
        return term_sum

    @classmethod
    def from_rz(
        cls: "type[PauliTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "PauliTermSum[PauliString]":
        """
        Construct the generator of an RZ gate on one qubit.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of qubits in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        return cls.from_phase(instr, q_indices, n_modes)

    @classmethod
    def from_cp(
        cls: "type[PauliTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "PauliTermSum[PauliString]":
        """
        Construct the generator of a controlled-phase gate on two qubits.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of qubits in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        i, j = q_indices
        phi = float(instr.params[0])

        term_sum = cls()
        for gen, coeff in _cp_terms(phi, i, j, n_modes):
            term_sum.add(gen, coeff)
        return term_sum

    @classmethod
    def from_swap(
        cls: "type[PauliTermSum[Any]]",
        instr: "Instruction | None",
        q_indices: list[int],
        n_modes: int,
    ) -> "PauliTermSum[PauliString]":
        """
        Construct the generator of a SWAP gate on two qubits.

        Args:
            instr: The gate instruction, or None. SWAP has no parameters.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of qubits in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        i, j = q_indices
        xy_bits = BitMask((1 << i) | (1 << j))
        angle = math.pi / 2

        term_sum = cls()
        term_sum.add(PauliString(xy_bits, BitMask(0), n_modes), angle)  # XX
        term_sum.add(PauliString(xy_bits, xy_bits, n_modes), angle)  # YY
        term_sum.add(PauliString(BitMask(0), xy_bits, n_modes), angle)  # ZZ
        return term_sum

    @classmethod
    def from_x(
        cls: "type[PauliTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "PauliTermSum[PauliString]":
        """
        Construct the generator of an X gate on one qubit.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of qubits in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        i = q_indices[0]
        term_sum = cls()
        term_sum.add(PauliString(BitMask(1 << i), BitMask(0), n_modes), math.pi)
        return term_sum

    @classmethod
    def from_sparse_pauli_op(
        cls: "type[PauliTermSum[Any]]", op: SparsePauliOp
    ) -> "PauliTermSum[PauliString]":
        """
        Construct a term sum from a Qiskit `SparsePauliOp`.

        Args:
            op: The operator to convert. Its coefficients must be real.

        Returns:
            The equivalent term sum.

        Raises:
            ValueError: If a coefficient has a nonzero imaginary part.
        """
        term_sum = cls()
        n_qubits = op.num_qubits
        for pauli_str, coeff in op.to_list():
            if coeff.imag != 0:
                raise ValueError("PauliTermSum requires real Pauli coefficients")
            x = 0
            z = 0
            for q in range(n_qubits):
                p = pauli_str[n_qubits - 1 - q]  # Qiskit uses big-endian notation
                if p in ("X", "Y"):
                    x |= 1 << q
                if p in ("Z", "Y"):
                    z |= 1 << q
            gen = PauliString(BitMask(x), BitMask(z), n_qubits)
            term_sum.add(gen, float(coeff.real))
        return term_sum

    def to_sparse_pauli_op(self) -> SparsePauliOp:
        """
        Convert this term sum to a Qiskit `SparsePauliOp`.

        Returns:
            The equivalent operator with simplified terms.

        Raises:
            ValueError: If the term sum is empty, because the number of qubits is unknown.
        """
        items = self.items()
        if not items:
            raise ValueError("Cannot convert empty PauliTermSum to SparsePauliOp")
        pairs = []
        for ps, coeff in items:
            n_qubits = ps.n_qubits
            chars = []
            # Use big-endian order with the highest qubit first.
            for q in range(n_qubits - 1, -1, -1):
                bx = (ps.x >> q) & 1
                bz = (ps.z >> q) & 1
                if bx and bz:
                    chars.append("Y")
                elif bx:
                    chars.append("X")
                elif bz:
                    chars.append("Z")
                else:
                    chars.append("I")
            pairs.append(("".join(chars), coeff))
        return SparsePauliOp.from_list(pairs).simplify()
