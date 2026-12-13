"""Canonical Dirac strings (arXiv:2611.32902, Sections II and Appendix B)."""

from __future__ import annotations

from typing import Literal

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin, sqrt


class Dirac(Basis):
    """Local bits 0, 1, 2, 3 mean I, creation, annihilation, density."""

    local_dim = 2
    tensor_bits_per_site = 4

    @staticmethod
    def local_matrix(label: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return a local Dirac matrix, including the parity operator."""
        matrices = (
            ((1, 0), (0, 1)),
            ((0, 0), (1, 0)),
            ((0, 1), (0, 0)),
            ((0, 0), (0, 1)),
            ((1, 0), (0, -1)),
        )
        return matrices[label] if label < len(matrices) else ((0, 0), (0, 0))

    def tensor_product(self) -> tuple[tuple[int, ...], complex]:
        """Apply Jordan-Wigner parity strings to the local Dirac matrices."""
        labels, _ = super().tensor_product()
        output = [0] * len(labels)
        parity = False
        phase = 1
        for site in reversed(range(len(labels))):
            label = labels[site]
            output[site] = 4 if parity and label == 0 else label
            if parity and label in (2, 3):
                phase = -phase
            parity ^= label in (1, 2)
        return tuple(output), phase

    @property
    def n_bits(self) -> int:
        """Logical width of the term key."""
        return 2 * self.n_units

    def product(self, other: Dirac) -> Expansion | Literal[0]:
        """Canonical multiplication, including contractions and zero products."""
        ac = self.bits[0::2]
        aa = self.bits[1::2]
        bc = other.bits[0::2]
        ba = other.bits[1::2]
        # Reject nilpotent local products across the whole register.
        if ((ac & bc & ~aa) | (aa & ba & ~bc)).any():
            return 0
        contractions = (~ac & aa) & (bc & ~ba)
        creation = ac | (bc & ~aa)
        annihilation = ba | (aa & ~bc)
        crossings = ((ac ^ aa) & (bc ^ ba).prefix_parity()).count()
        result = 0 * self
        # A contraction contributes identity minus density. Each selected
        # subset bit adds the density factor to both output planes.
        for subset in contractions.subsets():
            key = (creation | subset).interleave(annihilation | subset)
            result = result + ((-1) ** (crossings + subset.count())) * self.with_bits(key)
        return result

    def adjoint(self) -> Expansion:
        """Reverse odd local factors and exchange creation with annihilation."""
        creation = self.bits[0::2]
        annihilation = self.bits[1::2]
        singles = (creation ^ annihilation).count()
        sign = (-1) ** ((singles * (singles - 1)) // 2)
        return sign * self.with_bits(annihilation.interleave(creation))  # type: ignore[no-any-return]  # typeshed types int ** int as Any

    def weight(self) -> int:
        """Count annihilation operators (Dirac weight)."""
        return self.bits[1::2].count()

    def overlap(self, state: BitMask) -> complex:
        """Diagonal matrix element in a Fock state."""
        creation = self.bits[0::2]
        annihilation = self.bits[1::2]
        if (creation ^ annihilation).any():
            return 0
        if (annihilation & ~state.bits).any():
            return 0
        return 1

    def conjugate(
        self, generator: Dirac, angle: float, generator_phase: complex = 1
    ) -> Dirac | Expansion:
        """Rotate by a phased Hermitian completion. Paired strings use Re(phase) eta."""
        identity = self.with_bits(BitMask(0, n_bits=self.n_bits))
        if (generator.bits[0::2] ^ generator.bits[1::2]).any():
            scale = sqrt(
                generator_phase.real * generator_phase.real
                + generator_phase.imag * generator_phase.imag
            )
            if scale == 0:
                return self
            phase = generator_phase / scale
            g = phase * generator + phase.conjugate() * generator.adjoint()
            u = (
                identity
                + (-1j * sin(scale * angle / 2)) * g
                + (cos(scale * angle / 2) - 1) * g.product(g)
            )
        else:
            theta = generator_phase.real * angle / 2
            u = identity + (cos(theta) - 1 - 1j * sin(theta)) * generator
        return u.adjoint().product(self).product(u)
