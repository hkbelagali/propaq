"""Hermitian Majorana monomials in Jordan-Wigner mode order."""

from __future__ import annotations

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin

from .pauli import Pauli


class Majorana(Basis):
    """One site (two Majorana modes) per unit."""

    local_dim = 2
    coefficient_dtype = "float64"
    clifford_frame = True
    local_matrix = staticmethod(Pauli.local_matrix)

    def tensor_product(self) -> tuple[tuple[int, ...], complex]:
        """Convert the monomial to local Pauli labels and a phase."""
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
        """Logical width of the term key."""
        return 2 * self.n_units

    def product(self, other: Majorana) -> Expansion:
        """Multiply Hermitian monomials with fermionic reordering signs."""
        return (1j ** (self._phase_exponent(other) % 4)) * self.with_bits(self.bits ^ other.bits)

    def _phase_exponent(self, other: Majorana) -> int:
        """Exponent of i in the product phase."""
        result = self.with_bits(self.bits ^ other.bits)
        crossings = (self.bits & other.bits.prefix_parity()).count()
        return (
            ((self.bits.count() >> 1) & 1)
            + ((other.bits.count() >> 1) & 1)
            - ((result.bits.count() >> 1) & 1)
            + 2 * crossings
        )

    def commutes(self, other: Majorana) -> bool:
        """Test fermionic commutation."""
        return (self.bits.count() * other.bits.count() + (self.bits & other.bits).count()) % 2 == 0

    def adjoint(self) -> Majorana:
        """Hermitian conjugate."""
        return self

    def weight(self) -> int:
        """Pauli weight of the Jordan-Wigner image."""
        even = self.bits[0::2]
        odd = self.bits[1::2]
        single = even ^ odd
        occupied = even | odd
        string = single.prefix_parity() ^ single
        if single.count() % 2 == 1:
            string = ~string
        return (single | (occupied ^ string)).count()

    def overlap(self, state: BitMask) -> complex:
        """Diagonal matrix element in a Fock state."""
        even = self.bits[0::2]
        odd = self.bits[1::2]
        if (even ^ odd).any():
            return 0
        paired = even & odd
        empty = (paired & ~state.bits).count()
        return (-1) ** ((paired.count() >> 1) + empty)  # type: ignore[no-any-return]  # typeshed types int ** int as Any

    def conjugate(self, generator: Majorana, angle: float) -> Majorana | Expansion:
        """Apply exp(-i angle generator / 2) in the Heisenberg picture."""
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (((self._phase_exponent(generator) - 1) >> 1) & 1)
        return cos(angle) * self + (sign * sin(angle)) * self.with_bits(self.bits ^ generator.bits)
