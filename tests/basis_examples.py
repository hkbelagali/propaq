"""
Custom basis definitions shared by integration tests.
"""

from __future__ import annotations

import cmath
import math
from math import pi as PI
from typing import Literal

import numpy as np

from propaq import Basis, BitMask, Dirac, Expansion
from propaq.math import cos, sin


class Weyl(Basis):
    """
    Weyl strings with packed local X/Z exponents.
    """

    dimension = 4
    digit_bits = 2
    local_dim = 4
    tensor_bits_per_site = 4
    tau = cmath.exp(1j * math.pi / 4)
    omega = 1j

    @property
    def n_bits(self):
        return 2 * self.digit_bits * self.n_units

    @property
    def n_state_bits(self):
        return self.digit_bits * self.n_units

    def x(self, site):
        start = 2 * self.digit_bits * site
        return self.bits[start : start + self.digit_bits].to_int()

    def z(self, site):
        start = self.digit_bits * (2 * site + 1)
        return self.bits[start : start + self.digit_bits].to_int()

    def product(self, other):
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

    def adjoint(self):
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

    def weight(self):
        result = 0
        for site in range(self.n_units):
            if self.x(site) != 0 or self.z(site) != 0:
                result = result + 1
        return result

    def overlap(self, state):
        exponent = 0
        for site in range(self.n_units):
            if self.x(site) != 0:
                return 0
            start = self.digit_bits * site
            digit = state.bits[start : start + self.digit_bits].to_int()
            exponent = exponent + self.z(site) * digit
        return self.omega ** (exponent % self.dimension)

    def commutes(self, other):
        character = 0
        for site in range(self.n_units):
            character = character + self.z(site) * other.x(site) - self.x(site) * other.z(site)
        return character % self.dimension == 0

    def conjugate(self, generator, angle):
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
                    * (self.omega ** ((-k * m) % self.dimension))
                    / self.dimension
                )
            unitary = unitary + coefficient * power
            power = power.product(generator)
        return unitary.adjoint().product(self).product(unitary)

    def noise(self, strength):
        return ((1 - strength) ** self.weight()) * self

    @classmethod
    def local_matrix(cls, label):
        a = label & ((1 << cls.digit_bits) - 1)
        b = label >> cls.digit_bits
        if a >= cls.dimension or b >= cls.dimension:
            return np.zeros((cls.dimension, cls.dimension), dtype=complex)
        x = np.roll(np.eye(cls.dimension), 1, axis=0)
        z = np.diag(cls.omega ** np.arange(cls.dimension))
        return cls.tau ** (a * b) * np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(z, b)


class SitewiseDirac(Dirac):
    """
    Scalar local multiplication used as an independent algebra reference.
    """

    def product(self, other: Dirac) -> Expansion | Literal[0]:
        """
        Canonical multiplication, including contractions and zero products.
        """
        ac = self.bits[0::2]
        aa = self.bits[1::2]
        bc = other.bits[0::2]
        ba = other.bits[1::2]
        contractions = (~ac & aa) & (bc & ~ba)
        crossings = ((ac ^ aa) & (bc ^ ba).prefix_parity()).count()
        result = 0 * self
        for subset in contractions.subsets():
            key = BitMask(0, n_bits=self.n_bits)
            for site in range(self.n_units):
                a = self.bits[2 * site : 2 * site + 2].to_int()
                b = other.bits[2 * site : 2 * site + 2].to_int()
                if a == 0:
                    local = b
                elif b == 0:
                    local = a
                elif a == 1 and b == 2:
                    local = 3
                elif a == 2 and b == 1:
                    if subset[site] == 1:
                        local = 3
                    else:
                        local = 0
                elif a == 3 and b == 1:
                    local = 1
                elif a == 2 and b == 3:
                    local = 2
                elif a == 3 and b == 3:
                    local = 3
                else:
                    return 0
                key = key | (BitMask(local, n_bits=self.n_bits) << (2 * site))
            result = result + ((-1) ** (crossings + subset.count())) * self.with_bits(key)
        return result
