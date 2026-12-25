"""Pauli strings with a compiled amplitude-loss action."""

from __future__ import annotations

from abc import abstractmethod

from propaq.bases.pauli import Pauli
from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import sqrt


class _LossChannel(Basis):
    """Require occupation and annihilation operators for a compiled loss action."""

    @abstractmethod
    def occupation(self) -> Expansion:
        """Return the site-zero number operator in this basis."""

    @abstractmethod
    def annihilation(self) -> Expansion:
        """Return the site-zero lowering operator in this basis."""

    def noise(self, strength: float) -> Expansion:
        """Apply the adjoint loss channel with probability strength.

        Args:
            strength: A probability in [0, 1]. For a rate gamma and interval h,
                use 1-exp(-gamma*h). BasisNoise applies this once per layer.
        """
        identity = self.with_bits(BitMask(0, n_bits=self.n_bits))
        stay = identity + (sqrt(1 - strength) - 1) * self.occupation()
        jump = sqrt(strength) * self.annihilation()
        return stay.adjoint().product(self).product(stay) + jump.adjoint().product(self).product(
            jump
        )


class LossPauli(Pauli, _LossChannel):
    """Keep the Pauli layout and add amplitude damping on site zero.

    Enable the action with BasisNoise(p), where 0 <= p <= 1.
    The lowering operator is (X+iY)/2 and the number operator is (I-Z)/2.
    Other sites retain their coherent algebra and are not directly damped.
    """

    coefficient_dtype = "complex128"

    def occupation(self) -> Expansion:
        """Return (I-Z)/2 on site zero."""
        identity = self.with_bits(BitMask(0, n_bits=self.n_bits))
        z = self.with_bits(BitMask(2, n_bits=self.n_bits))
        return 0.5 * (identity - z)

    def annihilation(self) -> Expansion:
        """Return (X+iY)/2 on site zero."""
        x = self.with_bits(BitMask(1, n_bits=self.n_bits))
        y = self.with_bits(BitMask(3, n_bits=self.n_bits))
        return 0.5 * (x + 1j * y)
