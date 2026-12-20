"""Hermitian Pauli strings, with interleaved X and Z bits."""

from __future__ import annotations

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin


class Pauli(Basis):
    """One qubit per unit. Local bits 0, 1, 2, and 3 mean I, X, Z, and Y."""

    local_dim = 2
    coefficient_dtype = "float64"
    clifford_frame = True

    @staticmethod
    def local_matrix(label: int) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
        """Return I, X, Z, or Y in the local bit order."""
        return (
            ((1, 0), (0, 1)),
            ((0, 1), (1, 0)),
            ((1, 0), (0, -1)),
            ((0, -1j), (1j, 0)),
        )[label]

    @property
    def n_bits(self) -> int:
        """Logical width of the term key."""
        return 2 * self.n_units

    @property
    def x(self) -> BitMask:
        """Packed X bits."""
        return self.bits[0::2]

    @property
    def z(self) -> BitMask:
        """Packed Z bits."""
        return self.bits[1::2]

    def product(self, other: Pauli) -> Expansion:
        """Multiply two Hermitian strings, retaining the complex phase."""
        return (1j ** (self._phase_exponent(other) % 4)) * self.with_bits(self.bits ^ other.bits)

    def _phase_exponent(self, other: Pauli) -> int:
        """Exponent of i in the product phase."""
        result = self.with_bits(self.bits ^ other.bits)
        return (
            (self.x & self.z).count()
            + (other.x & other.z).count()
            - (result.x & result.z).count()
            + 2 * (self.z & other.x).count()
        )

    def commutes(self, other: Pauli) -> bool:
        """Test symplectic commutation."""
        return ((self.x & other.z).count() + (self.z & other.x).count()) % 2 == 0

    def adjoint(self) -> Pauli:
        """Hermitian conjugate."""
        return self

    def weight(self) -> int:
        """Count nonidentity qubits."""
        return (self.x | self.z).count()

    def overlap(self, state: BitMask) -> complex:
        """Diagonal matrix element in a computational basis state."""
        if self.x.any():
            return 0
        return (-1) ** (self.z & state.bits).count()  # type: ignore[no-any-return]  # typeshed types int ** int as Any

    def conjugate(self, generator: Pauli, angle: float) -> Pauli | Expansion:
        """Apply exp(-i angle generator / 2) in the Heisenberg picture."""
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (((self._phase_exponent(generator) - 1) >> 1) & 1)
        return cos(angle) * self + (sign * sin(angle)) * self.with_bits(self.bits ^ generator.bits)
