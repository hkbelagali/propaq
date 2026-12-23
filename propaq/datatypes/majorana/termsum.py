"""
Sums of Majorana terms.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Any, Generic, TypeGuard, TypeVar

from qiskit.circuit import Instruction
from qiskit.quantum_info import SparsePauliOp

from propaq._rust_core import MajoranaTermSum as _RustMajoranaTermSum
from propaq.datatypes.majorana import MajoranaMonomial

from ..abstract import BitMask

T = TypeVar("T")


def _xx_plus_yy_terms(theta, i: int, j: int, n_modes: int) -> list[tuple[MajoranaMonomial, Any]]:
    """
    Return the generators and coefficients of an XX+YY gate.

    The angle can be a number or a Qiskit `ParameterExpression`.
    """
    lo, hi = min(i, j), max(i, j)
    d = hi - lo
    factor = theta / 2.0

    jw_string = 0
    for k in range(lo + 1, hi):
        jw_string |= (1 << (2 * k)) | (1 << (2 * k + 1))

    sign = 1 if ((d - 1) // 2) % 2 == 0 else -1

    if i > j:
        m1_bits = BitMask((1 << (2 * hi)) | jw_string | (1 << (2 * lo + 1)))
        m2_bits = BitMask((1 << (2 * hi + 1)) | jw_string | (1 << (2 * lo)))
        sign1, sign2 = -sign * factor, sign * factor
    else:
        m1_bits = BitMask((1 << (2 * lo)) | jw_string | (1 << (2 * hi + 1)))
        m2_bits = BitMask((1 << (2 * lo + 1)) | jw_string | (1 << (2 * hi)))
        sign1, sign2 = sign * factor, -sign * factor

    return [
        (MajoranaMonomial(m1_bits, n_modes, is_number_preserving=False), sign1),
        (MajoranaMonomial(m2_bits, n_modes, is_number_preserving=False), sign2),
    ]


def _rz_terms(raw_angle, q: int, n_modes: int) -> list[tuple[MajoranaMonomial, Any]]:
    """
    Return the generators and coefficients of a Z rotation.

    The angle can be a number or a Qiskit `ParameterExpression`.
    In the Jordan-Wigner convention, the coefficient is the negated angle.
    """
    modes_n = BitMask((1 << (2 * q)) | (1 << (2 * q + 1)))
    m_q = MajoranaMonomial(modes_n, n_modes, is_number_preserving=True)
    return [(m_q, -raw_angle)]


def _cp_terms(phi, i: int, j: int, n_modes: int) -> list[tuple[MajoranaMonomial, Any]]:
    """
    Return the generators and coefficients of a controlled-phase gate.

    The angle can be a number or a Qiskit `ParameterExpression`.
    """
    modes_i = BitMask((1 << (2 * i)) | (1 << (2 * i + 1)))
    modes_j = BitMask((1 << (2 * j)) | (1 << (2 * j + 1)))
    modes_4 = BitMask(modes_i | modes_j)
    return [
        (MajoranaMonomial(modes_i, n_modes), -phi / 2),
        (MajoranaMonomial(modes_j, n_modes), -phi / 2),
        (MajoranaMonomial(modes_4, n_modes), phi / 2),
    ]


def _ladder_factor_monomials(
    mode: int, is_raise: bool, n_modes: int
) -> list[tuple[MajoranaMonomial, complex]]:
    """
    Return the monomials and coefficients of one ladder operator.

    The Majorana operators `gamma` give the expansion below.

    ```text
    a_p^dagger = (gamma_2p - i * gamma_2p+1) / 2
    a_p        = (gamma_2p + i * gamma_2p+1) / 2
    ```
    """
    even = MajoranaMonomial(BitMask(1 << (2 * mode)), n_modes, is_number_preserving=False)
    odd = MajoranaMonomial(BitMask(1 << (2 * mode + 1)), n_modes, is_number_preserving=False)
    odd_coeff = -0.5j if is_raise else 0.5j
    return [(even, 0.5), (odd, odd_coeff)]


def _expand_ladder_term(
    actions: Sequence[tuple[int, bool]], coeff: complex, n_modes: int
) -> dict[int, complex]:
    """
    Expand a product of ladder operators into bitmasks and complex coefficients.

    The `actions` argument lists the mode index and creation flag of each operator, in
    operator order.
    """
    acc: dict[int, complex] = {}
    factor_options = [
        _ladder_factor_monomials(mode, is_raise, n_modes) for mode, is_raise in actions
    ]

    for combo in itertools.product(*factor_options):
        if not combo:
            acc[0] = acc.get(0, 0) + coeff
            continue
        monomial, phase = combo[0]
        for next_monomial, next_coeff in combo[1:]:
            step_phase, monomial = monomial @ next_monomial
            phase = phase * step_phase * next_coeff
        acc[monomial.modes] = acc.get(monomial.modes, 0) + phase * coeff

    return acc


def _flush_ladder_terms(
    term_sum: "MajoranaTermSum", acc: dict[int, complex], n_modes: int, tol: float = 1e-9
) -> None:
    """
    Add accumulated ladder coefficients to a term sum.

    Raises:
        ValueError: If a coefficient has a non-negligible imaginary part.
    """
    n_qubits = n_modes // 2
    for bitmask, value in acc.items():
        if abs(value.imag) > tol:
            raise ValueError(
                f"Non-Hermitian contribution for modes {bitmask}: {value}. "
                "The source operator may not be Hermitian."
            )
        if abs(value.real) <= tol:
            continue
        is_np = all(((bitmask >> (2 * q)) & 3) in (0, 3) for q in range(n_qubits))
        m = MajoranaMonomial(BitMask(bitmask), n_modes, is_number_preserving=is_np)
        term_sum.add(m, value.real)


def _jw_inverse_transform(modes: int, n_qubits: int) -> tuple[str, complex]:
    """
    Return the Pauli string and forward phase of a Majorana bitmask.
    """
    fwd_phase: complex = 1 + 0j
    z_parity = 0
    chars: list[str] = []
    for q in range(n_qubits - 1, -1, -1):
        be = (modes >> (2 * q)) & 1
        bo = (modes >> (2 * q + 1)) & 1
        if be == 0 and bo == 0:
            chars.append("Z" if z_parity else "I")
        elif be == 1 and bo == 0:
            if z_parity == 0:
                chars.append("X")
            else:
                chars.append("Y")
                fwd_phase *= -1j
            z_parity ^= 1
        elif be == 0 and bo == 1:
            if z_parity == 0:
                chars.append("Y")
            else:
                chars.append("X")
                fwd_phase *= 1j
            z_parity ^= 1
        else:
            chars.append("Z" if z_parity == 0 else "I")
            fwd_phase *= 1j
    return "".join(chars), fwd_phase


def _jw_transform(pauli_str: str, n_qubits: int) -> tuple[int, complex]:
    """
    Return the Majorana bitmask and forward phase of a Pauli string.
    """
    modes = 0
    z_parity = 0
    fwd_phase: complex = 1 + 0j
    for q in range(n_qubits - 1, -1, -1):
        p = pauli_str[n_qubits - 1 - q]
        if p == "I":
            if z_parity:
                modes |= (1 << (2 * q)) | (1 << (2 * q + 1))
                fwd_phase *= 1j
        elif p == "X":
            if z_parity == 0:
                modes |= 1 << (2 * q)
            else:
                modes |= 1 << (2 * q + 1)
                fwd_phase *= 1j
            z_parity ^= 1
        elif p == "Y":
            if z_parity == 0:
                modes |= 1 << (2 * q + 1)
            else:
                modes |= 1 << (2 * q)
                fwd_phase *= -1j
            z_parity ^= 1
        elif p == "Z":
            if z_parity == 0:
                modes |= (1 << (2 * q)) | (1 << (2 * q + 1))
                fwd_phase *= 1j
    return modes, fwd_phase


def is_majorana_term_sum(obj: object) -> "TypeGuard[MajoranaTermSum[Any]]":
    """
    Return whether an object is a `MajoranaTermSum` or a bare Rust instance of it.

    Args:
        obj: The object to test.
    """
    return isinstance(obj, _RustMajoranaTermSum)


class MajoranaTermSum(_RustMajoranaTermSum, Generic[T]):
    r"""
    A sum of Majorana monomials.

    ```math
    \sum_i c_i M_i
    ```

    The Rust backend stores the terms. This class adds Python constructors and
    conversions.
    """

    @classmethod
    def from_xx_plus_yy(
        cls: "type[MajoranaTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct the generator of an XX+YY gate on two qubits.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of Majorana modes in the system.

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
        cls: "type[MajoranaTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct the generator of a phase gate on one qubit.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of Majorana modes in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        q = q_indices[0]
        theta = float(instr.params[0])

        term_sum = cls()
        for gen, coeff in _rz_terms(theta, q, n_modes):
            term_sum.add(gen, coeff)
        return term_sum

    @classmethod
    def from_rz_angle(
        cls: "type[MajoranaTermSum[Any]]", q: int, angle: float, n_modes: int
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct the generator of an RZ rotation from its angle.

        Args:
            q: The index of the qubit that the gate acts on.
            angle: The rotation angle in radians.
            n_modes: The total number of Majorana modes in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        term_sum = cls()
        for gen, coeff in _rz_terms(angle, q, n_modes):
            term_sum.add(gen, coeff)
        return term_sum

    @classmethod
    def from_rz(
        cls: "type[MajoranaTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct the generator of an RZ gate on one qubit.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of Majorana modes in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        return cls.from_phase(instr, q_indices, n_modes)

    @classmethod
    def from_cp(
        cls: "type[MajoranaTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct the generator of a controlled-phase gate on two qubits.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of Majorana modes in the system.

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
        cls: "type[MajoranaTermSum[Any]]",
        instr: "Instruction | None",
        q_indices: list[int],
        n_modes: int,
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct the generator of a SWAP gate on two qubits.

        Args:
            instr: The gate instruction, or None. SWAP has no parameters.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of Majorana modes in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        i, j = q_indices
        lo, hi = min(i, j), max(i, j)
        d = hi - lo
        angle = math.pi / 2

        jw_string = 0
        for k in range(lo + 1, hi):
            jw_string |= (1 << (2 * k)) | (1 << (2 * k + 1))

        sign = 1 if ((d - 1) // 2) % 2 == 1 else -1

        m1_bits = BitMask((1 << (2 * lo)) | jw_string | (1 << (2 * hi + 1)))
        m2_bits = BitMask((1 << (2 * lo + 1)) | jw_string | (1 << (2 * hi)))
        m3_bits = BitMask(
            (1 << (2 * lo)) | (1 << (2 * lo + 1)) | (1 << (2 * hi)) | (1 << (2 * hi + 1))
        )

        term_sum = cls()
        term_sum.add(MajoranaMonomial(m1_bits, n_modes, is_number_preserving=False), angle)
        term_sum.add(MajoranaMonomial(m2_bits, n_modes, is_number_preserving=False), -angle)
        term_sum.add(MajoranaMonomial(m3_bits, n_modes), sign * angle)

        return term_sum

    @classmethod
    def from_x(
        cls: "type[MajoranaTermSum[Any]]",
        instr: Instruction,
        q_indices: list[int],
        n_modes: int,
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct the generator of an X gate on one qubit.

        Args:
            instr: The gate instruction.
            q_indices: The indices of the qubits that the gate acts on.
            n_modes: The total number of Majorana modes in the system.

        Returns:
            The generator of the gate as a term sum.
        """
        i = q_indices[0]
        angle = math.pi

        term_sum = cls()

        modes = BitMask((1 << (2 * i + 1)) - 1)
        term_sum.add(MajoranaMonomial(modes, n_modes, is_number_preserving=False), angle)

        return term_sum

    @classmethod
    def from_sparse_pauli_op(
        cls: "type[MajoranaTermSum[Any]]", op: SparsePauliOp
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct a term sum from a Qiskit `SparsePauliOp`.

        The constructor applies the Jordan-Wigner transform to each Pauli string.

        Args:
            op: The operator to convert. Its coefficients must be real.

        Returns:
            The equivalent term sum.

        Raises:
            ValueError: If a coefficient has a nonzero imaginary part.
        """
        term_sum = cls()
        n_qubits = op.num_qubits
        n_modes = 2 * n_qubits

        for pauli_str, coeff in op.to_list():
            if coeff.imag != 0:
                raise ValueError("MajoranaTermSum requires real Pauli coefficients")
            modes, fwd_phase = _jw_transform(pauli_str, n_qubits)

            k = bin(modes).count("1")
            e = (k // 2) % 2
            hermiticity_factor = 1j**e

            effective_coeff = coeff / (hermiticity_factor * fwd_phase)

            is_np = all(((modes >> (2 * q)) & 3) in (0, 3) for q in range(n_qubits))
            m = MajoranaMonomial(BitMask(modes), n_modes, is_number_preserving=is_np)
            term_sum.add(m, float(effective_coeff.real))

        return term_sum

    @classmethod
    def from_openfermion(
        cls: "type[MajoranaTermSum[Any]]", op: Any, n_modes: int
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct a term sum from an OpenFermion `FermionOperator`.

        Install the optional `openfermion` extra with `pip install propaq[openfermion]`.

        Args:
            op: The Hermitian operator to convert.
            n_modes: The total number of Majorana modes in the system.

        Returns:
            The equivalent term sum.

        Raises:
            ImportError: If OpenFermion is not installed.
            ValueError: If the operator is not Hermitian.
        """
        try:
            import openfermion  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "OpenFermion support requires the optional 'openfermion' extra: "
                "pip install propaq[openfermion]"
            ) from exc

        acc: dict[int, complex] = {}
        for term, coeff in op.terms.items():
            actions = [(mode, bool(action)) for mode, action in term]
            term_acc = _expand_ladder_term(actions, coeff, n_modes)
            for bitmask, value in term_acc.items():
                acc[bitmask] = acc.get(bitmask, 0) + value

        term_sum = cls()
        _flush_ladder_terms(term_sum, acc, n_modes)
        return term_sum

    @classmethod
    def from_ffsim(
        cls: "type[MajoranaTermSum[Any]]", obj: Any, n_modes: "int | None" = None
    ) -> "MajoranaTermSum[MajoranaMonomial]":
        """
        Construct a term sum from an ffsim operator.

        The object must support the ffsim `SupportsFermionOperator` protocol. Examples are
        `MolecularHamiltonian` and `DiagonalCoulombHamiltonian`. Install the optional `ffsim`
        extra with `pip install propaq[ffsim]`.

        Args:
            obj: The Hermitian ffsim object to convert.
            n_modes: The total number of Majorana modes in the system. The default is
                `4 * obj.norb` if the object has a `norb` attribute.

        Returns:
            The equivalent term sum.

        Raises:
            ImportError: If ffsim is not installed.
            ValueError: If the operator is not Hermitian, or if `n_modes` is None and
                the object has no `norb` attribute.
        """
        try:
            import ffsim
        except ImportError as exc:
            raise ImportError(
                "ffsim support requires the optional 'ffsim' extra: pip install propaq[ffsim]"
            ) from exc

        fermion_op = ffsim.fermion_operator(obj)
        norb = getattr(obj, "norb", None)
        if norb is None:
            if n_modes is None:
                raise ValueError("n_modes must be given when obj has no 'norb' attribute")
            norb = n_modes // 4
        elif n_modes is None:
            n_modes = 4 * norb

        acc: dict[int, complex] = {}
        for term, coeff in fermion_op.items():
            actions = [(spin * norb + orb, action) for action, spin, orb in term]
            term_acc = _expand_ladder_term(actions, coeff, n_modes)
            for bitmask, value in term_acc.items():
                acc[bitmask] = acc.get(bitmask, 0) + value

        term_sum = cls()
        _flush_ladder_terms(term_sum, acc, n_modes)
        return term_sum

    def to_sparse_pauli_op(self) -> SparsePauliOp:
        """
        Convert this term sum to a Qiskit `SparsePauliOp`.

        The method applies the inverse Jordan-Wigner transform to each monomial.

        Returns:
            The equivalent operator with simplified terms.

        Raises:
            ValueError: If the term sum is empty, because the number of qubits is unknown.
        """
        items = self.items()
        if not items:
            raise ValueError("Cannot convert empty MajoranaTermSum to SparsePauliOp")
        pairs = []
        for monomial, coeff in items:
            n_qubits = monomial.n_modes // 2
            pauli_str, fwd_phase = _jw_inverse_transform(monomial.modes, n_qubits)
            k = bin(monomial.modes).count("1")
            e = (k // 2) % 2
            hermiticity_factor = 1j**e
            original_coeff = coeff * hermiticity_factor * fwd_phase
            pairs.append((pauli_str, original_coeff))
        return SparsePauliOp.from_list(pairs).simplify()
