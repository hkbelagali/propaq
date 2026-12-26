"""
Qudit Weyl strings with packed shift and clock exponents.
"""

from __future__ import annotations

import cmath
from functools import cache
from math import pi as PI
from typing import Self

import numpy as np
from numpy.typing import NDArray

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin


class Weyl(Basis):
    """
    Define Weyl strings for an explicitly selected local dimension.

    Use `Qudit = Weyl.for_dimension(d)` for an integer dimension `d` of at least two.
    Pass `Qudit` to a propagator and use it to construct terms. There is no default
    dimension. All sites in one basis class have the same dimension.

    Each local operator is `W(a,b) = tau**(a*b) X**a Z**b`, where X shifts a state
    by one modulo `d`. The clock Z has eigenvalues `omega**m`, with
    `omega = exp(2*pi*i/d)` and `tau = exp(pi*i*(d+1)/d)`.
    This phase convention gives `W(a,b)**d = I` for even and odd dimensions.

    Each exponent uses `digit_bits = (d-1).bit_length()` bits. The local key is
    `a | (b << digit_bits)`. Site zero is the least significant operator digit.
    Reference states use `digit_bits` bits per site. Each exponent and reference
    state digit must be smaller than `d`.
    """

    dimension: int
    digit_bits: int
    local_dim: int
    tensor_bits_per_site: int
    tau: complex
    omega: complex

    @classmethod
    def for_dimension(cls, dimension: int) -> type[Weyl]:
        """
        Return a reusable Weyl basis class for one local dimension.

        Repeated calls on the same class and dimension return the same basis class.
        The compiler specializes its algebra and bit layout for this dimension.

        Args:
            dimension: The number of levels per site. Must be an integer of at least two.

        Returns:
            A configured basis class for terms and propagators.

        Raises:
            ValueError: If the dimension is not an integer of at least two.
        """
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 2:
            raise ValueError("Weyl dimension must be an integer of at least two")
        return _configured_weyl(cls, dimension)

    @classmethod
    def bits_per_unit(cls) -> int:
        """
        Return the configured operator width per site.

        Raises:
            TypeError: If no local dimension has been selected.
        """
        if not hasattr(cls, "dimension"):
            raise TypeError("select a Weyl dimension with Weyl.for_dimension(d)")
        return super().bits_per_unit()

    def __init__(self, bits: int | BitMask, *, n_units: int | None = None) -> None:
        """
        Construct a string with valid local shift and clock exponents.

        Args:
            bits: A packed integer key or a sized bitmask.
            n_units: The number of qudits. A sized mask can supply this value.

        Raises:
            TypeError: If no local dimension has been selected.
            ValueError: If any exponent is outside the local space.
        """
        super().__init__(bits, n_units=n_units)
        mask = (1 << self.digit_bits) - 1
        for site in range(self.n_units):
            local = self.bits.value >> (2 * self.digit_bits * site)
            if (local & mask) >= self.dimension or (
                (local >> self.digit_bits) & mask
            ) >= self.dimension:
                raise ValueError("Weyl exponents must be smaller than the local dimension")

    @classmethod
    def validate_initial_state(cls, state: int, n_units: int) -> None:
        """
        Reject reference states with unused local digits.

        Args:
            state: The packed reference-state integer.
            n_units: The number of qudits.

        Raises:
            ValueError: If the state has the wrong width or an invalid local digit.
        """
        cls.bits_per_unit()
        super().validate_initial_state(state, n_units)
        mask = (1 << cls.digit_bits) - 1
        for site in range(n_units):
            if ((state >> (cls.digit_bits * site)) & mask) >= cls.dimension:
                raise ValueError("reference-state digits must be smaller than the Weyl dimension")

    @property
    def n_bits(self) -> int:
        """
        Return the operator width for the selected local dimension.
        """
        return 2 * self.digit_bits * self.n_units

    @property
    def n_state_bits(self) -> int:
        """
        Return the reference-state width for the selected local dimension.
        """
        return self.digit_bits * self.n_units

    def x(self, site: int) -> int:
        """
        Return the shift exponent at a zero-based site.

        Args:
            site: The site index.
        """
        start = 2 * self.digit_bits * site
        return self.bits[start : start + self.digit_bits].to_int()

    def z(self, site: int) -> int:
        """
        Return the clock exponent at a zero-based site.

        Args:
            site: The site index.
        """
        start = self.digit_bits * (2 * site + 1)
        return self.bits[start : start + self.digit_bits].to_int()

    def product(self, other: Self) -> Expansion:
        """
        Multiply Weyl strings with their scalar phase.

        Args:
            other: The right operand in the same basis and system size.
        """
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
        """
        Invert local exponents and retain the adjoint phase.
        """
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
        """
        Count sites with nonidentity operators.
        """
        result = 0
        for site in range(self.n_units):
            if self.x(site) != 0 or self.z(site) != 0:
                result = result + 1
        return result

    def overlap(self, state: BitMask) -> complex:
        """
        Return a diagonal matrix element for valid packed qudit digits.

        Args:
            state: A reference state with valid digits for this dimension.
        """
        exponent = 0
        for site in range(self.n_units):
            if self.x(site) != 0:
                return 0
            start = self.digit_bits * site
            digit = state.bits[start : start + self.digit_bits].to_int()
            exponent = exponent + self.z(site) * digit
        return self.omega ** (exponent % self.dimension)

    def commutes(self, other: Self) -> bool:
        """
        Test whether the symplectic character is zero modulo the local dimension.

        Args:
            other: A term in the same basis and system size.
        """
        character = 0
        for site in range(self.n_units):
            character = character + self.z(site) * other.x(site) - self.x(site) * other.z(site)
        return character % self.dimension == 0

    def conjugate(
        self, generator: Self, angle: float, generator_phase: complex = 1
    ) -> Self | Expansion:
        """
        Rotate with the Hermitian part of a phased Weyl string.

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
        """
        Damp each nonidentity local factor by 1-strength.

        Args:
            strength: The local damping parameter.
        """
        return ((1 - strength) ** self.weight()) * self

    @classmethod
    def local_matrix(cls, label: int) -> NDArray[np.complex128]:
        """
        Return a local Weyl matrix, or zero for an unused packed label.

        Args:
            label: The packed local operator label.
        """
        cls.bits_per_unit()
        a, b = label & ((1 << cls.digit_bits) - 1), label >> cls.digit_bits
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


@cache
def _configured_weyl(base: type[Weyl], dimension: int) -> type[Weyl]:
    digit_bits = (dimension - 1).bit_length()
    return type(
        f"{base.__name__}D{dimension}",
        (base,),
        {
            "__module__": __name__,
            "dimension": dimension,
            "local_dim": dimension,
            "digit_bits": digit_bits,
            "tensor_bits_per_site": 2 * digit_bits,
            "tau": cmath.exp(1j * PI * (dimension + 1) / dimension),
            "omega": cmath.exp(2j * PI / dimension),
        },
    )
