"""Weyl algebra from the custom qudit notebook and fixed-emission controls."""

from __future__ import annotations

import cmath
import math

import numpy as np

from propaq import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin

PI = math.pi


class Weyl(Basis):
    """Weyl strings with packed local X/Z exponents."""

    dimension = 4
    digit_bits = 2
    local_dim = 4
    tensor_bits_per_site = 4
    tau = cmath.exp(1j * math.pi / 4)
    omega = 1j

    @property
    def n_bits(self) -> int:
        """Return the key width for the qudit register."""
        return 2 * self.digit_bits * self.n_units

    @property
    def n_state_bits(self) -> int:
        """Return the packed computational state width."""
        return self.digit_bits * self.n_units

    def x(self, site: int) -> int:
        """Return the local shift exponent."""
        start = 2 * self.digit_bits * site
        return self.bits[start : start + self.digit_bits].to_int()

    def z(self, site: int) -> int:
        """Return the local phase exponent."""
        start = self.digit_bits * (2 * site + 1)
        return self.bits[start : start + self.digit_bits].to_int()

    def product(self, other: Weyl) -> Expansion:
        """Return the canonical Weyl product with its scalar phase."""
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
            local = x | z << self.digit_bits
            key = key | BitMask(local, n_bits=self.n_bits) << 2 * self.digit_bits * site
        return self.tau ** (exponent % (2 * self.dimension)) * self.with_bits(key)

    def _digit_product(self, a0: BitMask, a1: BitMask, b0: BitMask, b1: BitMask) -> int:
        """Sum products of packed two-bit digits."""
        return (
            (a0 & b0).count() + 2 * ((a0 & b1).count() + (a1 & b0).count()) + 4 * (a1 & b1).count()
        )

    def adjoint(self) -> Expansion:
        """Return the inverse key with its adjoint phase."""
        key = BitMask(0, n_bits=self.n_bits)
        exponent = 0
        for site in range(self.n_units):
            a = self.x(site)
            b = self.z(site)
            x = -a % self.dimension
            z = -b % self.dimension
            exponent = exponent + a * b - x * z
            local = x | z << self.digit_bits
            key = key | BitMask(local, n_bits=self.n_bits) << 2 * self.digit_bits * site
        return self.tau ** (exponent % (2 * self.dimension)) * self.with_bits(key)

    def weight(self) -> int:
        """Return the number of nonidentity qudits."""
        if self.dimension == 4 and self.digit_bits == 2:
            occupied = self.bits | (self.bits >> 1) | (self.bits >> 2) | (self.bits >> 3)
            return occupied[0::4].count()
        result = 0
        for site in range(self.n_units):
            if self.x(site) != 0 or self.z(site) != 0:
                result = result + 1
        return result

    def overlap(self, state: BitMask) -> complex:
        """Return the diagonal matrix element in the packed reference state."""
        exponent = 0
        for site in range(self.n_units):
            if self.x(site) != 0:
                return 0
            start = self.digit_bits * site
            digit = state.bits[start : start + self.digit_bits].to_int()
            exponent = exponent + self.z(site) * digit
        return self.omega ** (exponent % self.dimension)

    def commutes(self, other: Weyl) -> bool:
        """Return the symplectic commutation test."""
        if self.dimension == 4 and self.digit_bits == 2:
            a0 = self.bits[0::2][0::2]
            a1 = self.bits[1::2][0::2]
            b0 = self.bits[0::2][1::2]
            b1 = self.bits[1::2][1::2]
            c0 = other.bits[0::2][0::2]
            c1 = other.bits[1::2][0::2]
            e0 = other.bits[0::2][1::2]
            e1 = other.bits[1::2][1::2]
            return (
                self._digit_product(b0, b1, c0, c1) - self._digit_product(a0, a1, e0, e1)
            ) % 4 == 0
        character = 0
        for site in range(self.n_units):
            character = character + self.z(site) * other.x(site) - self.x(site) * other.z(site)
        return character % self.dimension == 0

    def conjugate(self, generator: Weyl, angle: float) -> Weyl | Expansion:
        """Return the Fourier expansion of the Hermitian generator rotation."""
        if self.commutes(generator):
            return self
        identity = self.with_bits(BitMask(0, n_bits=self.n_bits))
        unitary = 0 * self
        power = 1 * identity
        for m in range(self.dimension):
            coefficient = 0j
            for k in range(self.dimension):
                phase = -angle * cos(2 * PI * k / self.dimension) / 2
                coefficient = (
                    coefficient
                    + (cos(phase) + 1j * sin(phase))
                    * self.omega ** (-k * m % self.dimension)
                    / self.dimension
                )
            unitary = unitary + coefficient * power
            power = power.product(generator)
        return unitary.adjoint().product(self).product(unitary)

    def noise(self, strength: float) -> Expansion:
        """Return the weight-dependent damping action."""
        return (1 - strength) ** self.weight() * self

    @classmethod
    def local_matrix(cls, label: int) -> np.ndarray:
        """Return the dense local shift and phase matrix."""
        a = label & (1 << cls.digit_bits) - 1
        b = label >> cls.digit_bits
        if a >= cls.dimension or b >= cls.dimension:
            return np.zeros((cls.dimension, cls.dimension), dtype=complex)
        x = np.roll(np.eye(cls.dimension), 1, axis=0)
        z = np.diag(cls.omega ** np.arange(cls.dimension))
        return np.asarray(
            cls.tau ** (a * b) * np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(z, b),
            dtype=complex,
        )


class Transfer(Basis):
    """Synthetic linear transfer used to calibrate the general action path."""

    @property
    def n_bits(self) -> int:
        """Return two key bits per unit."""
        return 2 * self.n_units

    def product(self, other: Transfer) -> Transfer:
        """Combine keys by XOR."""
        return self.with_bits(self.bits ^ other.bits)

    def adjoint(self) -> Transfer:
        """Return the same synthetic key."""
        return self

    def weight(self) -> int:
        """Count set bits."""
        return self.bits.count()

    def overlap(self, state: BitMask) -> complex:
        """Sum coefficients without a physical state interpretation."""
        return 1

    def conjugate(self, generator: Transfer, angle: float) -> Expansion:
        """Emit two positive contributions with a conserved coefficient sum."""
        return 0.75 * self + 0.25 * self.with_bits(self.bits ^ generator.bits)
