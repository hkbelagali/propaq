"""
Hermitian Majorana monomials in Jordan-Wigner mode order.
"""

from __future__ import annotations

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin

from .pauli import Pauli


class Majorana(Basis):
    """
    A Majorana monomial with one site, or two Majorana modes, per unit.
    """

    local_dim = 2
    """
    The dimension of the space of one site.
    """
    coefficient_dtype = "float64"
    """
    The default coefficient storage type of the basis.
    """
    clifford_frame = True
    """
    Whether the basis supports the Clifford frame.
    """
    local_matrix = staticmethod(Pauli.local_matrix)
    """
    The function that returns the matrix of I, X, Z, or Y for a local label.
    """

    def tensor_product(self) -> tuple[tuple[int, ...], complex]:
        """
        Convert the monomial to local Pauli labels.

        Returns:
            The local matrix labels in site order and an overall phase.
        """
        labels, _ = super().tensor_product()
        output = [0] * len(labels)
        phase = 1j ** ((self.bits.count() >> 1) & 1)
        parity = False
        for site in reversed(range(len(labels))):
            local = labels[site]
            label = (0, 1, 3, 2)[local]
            if local == 3:
                phase *= 1j
            if parity:
                phase *= (1, -1j, 1, 1j)[label]
                label ^= 2
            output[site] = label
            parity ^= local in (1, 2)
        return tuple(output), phase

    @property
    def n_bits(self) -> int:
        """
        The width of the term key in bits.
        """
        return 2 * self.n_units

    def product(self, other: Majorana) -> Expansion:
        """
        Multiply two Hermitian monomials.

        Args:
            other: The right operand.

        Returns:
            The product, with its phase and fermionic reordering sign.
        """
        return (1j ** (self._phase_exponent(other) % 4)) * self.with_bits(self.bits ^ other.bits)

    def _phase_exponent(self, other: Majorana) -> int:
        """
        Return the exponent of i in the product phase.
        """
        result = self.with_bits(self.bits ^ other.bits)
        crossings = (self.bits & other.bits.prefix_parity()).count()
        return (
            ((self.bits.count() >> 1) & 1)
            + ((other.bits.count() >> 1) & 1)
            - ((result.bits.count() >> 1) & 1)
            + 2 * crossings
        )

    def commutes(self, other: Majorana) -> bool:
        """
        Return whether this monomial commutes with another monomial.

        Args:
            other: The other monomial.
        """
        return (self.bits.count() * other.bits.count() + (self.bits & other.bits).count()) % 2 == 0

    def adjoint(self) -> Majorana:
        """
        Return the Hermitian conjugate, which is the monomial itself.
        """
        return self

    def weight(self) -> int:
        """
        Return the Pauli weight of the Jordan-Wigner image.
        """
        even = self.bits[0::2]
        odd = self.bits[1::2]
        single = even ^ odd
        occupied = even | odd
        string = single.prefix_parity() ^ single
        if single.count() % 2 == 1:
            string = ~string
        return (single | (occupied ^ string)).count()

    def overlap(self, state: BitMask) -> complex:
        """
        Return the diagonal matrix element in a Fock state.

        Args:
            state: The packed occupation bits.
        """
        even = self.bits[0::2]
        odd = self.bits[1::2]
        if (even ^ odd).any():
            return 0
        paired = even & odd
        empty = (paired & ~state.bits).count()
        return (-1) ** ((paired.count() >> 1) + empty)  # type: ignore[no-any-return]  # typeshed types int ** int as Any

    def conjugate(self, generator: Majorana, angle: float) -> Majorana | Expansion:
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
