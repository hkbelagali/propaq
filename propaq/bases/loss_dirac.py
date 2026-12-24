"""Dirac strings with a compiled fermionic-loss action."""

from propaq.bases.dirac import Dirac
from propaq.bases.loss_pauli import _LossChannel
from propaq.basis import Expansion
from propaq.bits import BitMask


class LossDirac(Dirac, _LossChannel):
    """Keep the Dirac layout and add particle loss on fermionic site zero.

    Enable the action with BasisNoise(p), where 0 <= p <= 1.
    The lowering and number operators have local keys two and three.
    Fermionic signs are supplied by the Dirac product and adjoint methods.
    """

    coefficient_dtype = "complex128"

    def occupation(self) -> Expansion:
        """Return the density string on site zero."""
        return 1 * self.with_bits(BitMask(3, n_bits=self.n_bits))

    def annihilation(self) -> Expansion:
        """Return the annihilation string on site zero."""
        return 1 * self.with_bits(BitMask(2, n_bits=self.n_bits))
