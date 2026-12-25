"""Majorana strings with a compiled fermionic-loss action."""

from propaq.bases.loss_pauli import _LossChannel
from propaq.bases.majorana import Majorana
from propaq.basis import Expansion
from propaq.bits import BitMask


class LossMajorana(Majorana, _LossChannel):
    """Keep the Majorana layout and add particle loss on fermionic site zero.

    Enable the action with BasisNoise(p), where 0 <= p <= 1.
    The lowering operator is (gamma_0+i gamma_1)/2.
    The number operator is (I+i gamma_0 gamma_1)/2.
    """

    coefficient_dtype = "complex128"

    def occupation(self) -> Expansion:
        """Return the site-zero density in Hermitian Majorana monomials."""
        identity = self.with_bits(BitMask(0, n_bits=self.n_bits))
        pair = self.with_bits(BitMask(3, n_bits=self.n_bits))
        return 0.5 * (identity + pair)

    def annihilation(self) -> Expansion:
        """Return (gamma_0+i gamma_1)/2."""
        even = self.with_bits(BitMask(1, n_bits=self.n_bits))
        odd = self.with_bits(BitMask(2, n_bits=self.n_bits))
        return 0.5 * (even + 1j * odd)
