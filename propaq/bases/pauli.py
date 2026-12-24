"""
Hermitian Pauli strings, with interleaved X and Z bits.
"""

from __future__ import annotations

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin


class Pauli(Basis):
    """
    A Pauli string with one qubit per unit.

    Local bits 0, 1, 2, and 3 mean I, X, Z, and Y.
    """

    local_dim = 2
    """
    The dimension of the space of one qubit.
    """
    coefficient_dtype = "float64"
    """
    The default coefficient storage type of the basis.
    """
    clifford_frame = True
    """
    Whether the basis supports the Clifford frame.
    """

    @staticmethod
    def local_matrix(label: int) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
        """
        Return the matrix of I, X, Z, or Y.

        Args:
            label: The local label in the bit order of the basis.
        """
        return (
            ((1, 0), (0, 1)),
            ((0, 1), (1, 0)),
            ((1, 0), (0, -1)),
            ((0, -1j), (1j, 0)),
        )[label]

    @property
    def n_bits(self) -> int:
        """
        The width of the term key in bits.
        """
        return 2 * self.n_units

    @property
    def x(self) -> BitMask:
        """
        The packed X bits.
        """
        return self.bits[0::2]

    @property
    def z(self) -> BitMask:
        """
        The packed Z bits.
        """
        return self.bits[1::2]

    def product(self, other: Pauli) -> Expansion:
        """
        Multiply two Hermitian strings.

        Args:
            other: The right operand.

        Returns:
            The product, with its complex phase.
        """
        return (1j ** (self._phase_exponent(other) % 4)) * self.with_bits(self.bits ^ other.bits)

    def _phase_exponent(self, other: Pauli) -> int:
        """
        Return the exponent of i in the product phase.
        """
        result = self.with_bits(self.bits ^ other.bits)
        return (
            (self.x & self.z).count()
            + (other.x & other.z).count()
            - (result.x & result.z).count()
            + 2 * (self.z & other.x).count()
        )

    def commutes(self, other: Pauli) -> bool:
        """
        Return whether this string commutes with another string.

        Args:
            other: The other string.
        """
        return ((self.x & other.z).count() + (self.z & other.x).count()) % 2 == 0

    def adjoint(self) -> Pauli:
        """
        Return the Hermitian conjugate, which is the string itself.
        """
        return self

    def weight(self) -> int:
        """
        Return the number of qubits with a nonidentity operator.
        """
        return (self.x | self.z).count()

    def overlap(self, state: BitMask) -> complex:
        """
        Return the diagonal matrix element in a computational basis state.

        Args:
            state: The packed bits of the basis state.
        """
        if self.x.any():
            return 0
        return (-1) ** (self.z & state.bits).count()  # type: ignore[no-any-return]  # typeshed types int ** int as Any

    def conjugate(self, generator: Pauli, angle: float) -> Pauli | Expansion:
        """
        Apply `exp(-i * angle * generator / 2)` in the Heisenberg picture.

        Args:
            generator: The generator of the rotation.
            angle: The rotation angle in radians.

        Returns:
            The rotated term or expansion.
        """
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (((self._phase_exponent(generator) - 1) >> 1) & 1)
        return cos(angle) * self + (sign * sin(angle)) * self.with_bits(self.bits ^ generator.bits)
