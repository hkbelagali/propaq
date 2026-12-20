"""Qutrit Weyl strings with packed shift and clock exponents."""

from __future__ import annotations

import cmath
from math import pi as PI
from typing import Self

import numpy as np
from numpy.typing import NDArray

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin


class Weyl(Basis):
    r"""Use W(a,b) = tau**(a*b) X**a Z**b on each three-level site.

    The local key is a | (b << 2), with a and b in {0, 1, 2}.
    X shifts a state by one modulo three and Z has eigenvalues omega**m.
    Here omega = exp(2*pi*i/3) and tau = exp(4*pi*i/3).
    Site zero is the least significant four-bit operator digit.
    Reference states use two bits per site and must have digits in {0, 1, 2}.
    """

    dimension = 3
    digit_bits = 2
    local_dim = 3
    tensor_bits_per_site = 4
    tau = cmath.exp(4j * PI / 3)
    omega = cmath.exp(2j * PI / 3)

    def __init__(self, bits: int | BitMask, *, n_units: int | None = None) -> None:
        """Construct a string with valid local shift and clock exponents.

        Args:
            bits: A packed integer key or a sized bitmask.
            n_units: The number of qutrits. A sized mask can supply this value.

        Raises:
            ValueError: If any exponent is outside {0, 1, 2}.
        """
        super().__init__(bits, n_units=n_units)
        for site in range(self.n_units):
            local = (self.bits.value >> (4 * site)) & 15
            if (local & 3) >= self.dimension or (local >> 2) >= self.dimension:
                raise ValueError("Weyl exponents must be smaller than the local dimension")

    @property
    def n_bits(self) -> int:
        """Return four operator bits per qutrit."""
        return 2 * self.digit_bits * self.n_units

    @property
    def n_state_bits(self) -> int:
        """Return two reference-state bits per qutrit."""
        return self.digit_bits * self.n_units

    def x(self, site: int) -> int:
        """Return the shift exponent at a zero-based site."""
        start = 2 * self.digit_bits * site
        return self.bits[start : start + self.digit_bits].to_int()

    def z(self, site: int) -> int:
        """Return the clock exponent at a zero-based site."""
        start = self.digit_bits * (2 * site + 1)
        return self.bits[start : start + self.digit_bits].to_int()

    def product(self, other: Self) -> Expansion:
        """Multiply Weyl strings with their symplectic scalar phase."""
        key = BitMask(0, n_bits=self.n_bits)
        exponent = 0
        for site in range(self.n_units):
            a = self.x(site)
            b = self.z(site)
            c = other.x(site)
            e = other.z(site)
            x = (a + c) % self.dimension
            z = (b + e) % self.dimension
            exponent = exponent + a * b + c * e + 2 * b * c - x * z
            local = x | (z << self.digit_bits)
            key = key | (BitMask(local, n_bits=self.n_bits) << (2 * self.digit_bits * site))
        return (self.tau ** (exponent % (2 * self.dimension))) * self.with_bits(key)

    def adjoint(self) -> Expansion:
        """Invert local exponents and retain the adjoint phase."""
        key = BitMask(0, n_bits=self.n_bits)
        exponent = 0
        for site in range(self.n_units):
            a = self.x(site)
            b = self.z(site)
            x = (-a) % self.dimension
            z = (-b) % self.dimension
            exponent = exponent + a * b - x * z
            local = x | (z << self.digit_bits)
            key = key | (BitMask(local, n_bits=self.n_bits) << (2 * self.digit_bits * site))
        return (self.tau ** (exponent % (2 * self.dimension))) * self.with_bits(key)

    def weight(self) -> int:
        """Count qutrits with nonidentity operators."""
        result = 0
        for site in range(self.n_units):
            if self.x(site) != 0 or self.z(site) != 0:
                result = result + 1
        return result

    def overlap(self, state: BitMask) -> complex:
        """Return a diagonal matrix element for valid packed qutrit digits."""
        exponent = 0
        for site in range(self.n_units):
            if self.x(site) != 0:
                return 0
            start = self.digit_bits * site
            digit = state.bits[start : start + self.digit_bits].to_int()
            exponent = exponent + self.z(site) * digit
        return self.omega ** (exponent % self.dimension)

    def commutes(self, other: Self) -> bool:
        """Test whether the symplectic character is zero modulo three."""
        character = 0
        for site in range(self.n_units):
            character = character + self.z(site) * other.x(site) - self.x(site) * other.z(site)
        return character % self.dimension == 0

    def conjugate(
        self, generator: Self, angle: float, generator_phase: complex = 1
    ) -> Self | Expansion:
        """Rotate with the Hermitian part of a phased Weyl string.

        Args:
            generator: A Weyl string W in the same space.
            angle: The angle in exp(-i angle G/2).
            generator_phase: The coefficient p in G=(p W+p.conjugate() W.adjoint())/2.
        """
        if self.commutes(generator):
            return self
        identity = self.with_bits(BitMask(0, n_bits=self.n_bits))
        unitary = 0 * self
        power = 1 * identity
        for m in range(self.dimension):
            coefficient = 0j
            for k in range(self.dimension):
                character = 2 * PI * k / self.dimension
                phase = (
                    -angle
                    * (
                        generator_phase.real * cos(character)
                        - generator_phase.imag * sin(character)
                    )
                    / 2
                )
                coefficient = coefficient + (
                    (cos(phase) + 1j * sin(phase))
                    * (self.omega ** ((-k * m) % self.dimension))
                    / self.dimension
                )
            unitary = unitary + coefficient * power
            power = power.product(generator)
        return unitary.adjoint().product(self).product(unitary)

    def noise(self, strength: float) -> Expansion:
        """Damp each nonidentity local factor by 1-strength."""
        return ((1 - strength) ** self.weight()) * self

    @classmethod
    def local_matrix(cls, label: int) -> NDArray[np.complex128]:
        """Return a local Weyl matrix, or zero for an unused packed label."""
        a, b = label & 3, label >> 2
        if label < 0 or a >= cls.dimension or b >= cls.dimension:
            return np.zeros((cls.dimension, cls.dimension), dtype=np.complex128)
        shift = np.roll(np.eye(cls.dimension, dtype=np.complex128), 1, axis=0)
        clock = np.diag(cls.omega ** np.arange(cls.dimension))
        return np.asarray(
            cls.tau ** (a * b)
            * np.linalg.matrix_power(shift, a)
            @ np.linalg.matrix_power(clock, b),
            dtype=np.complex128,
        )
