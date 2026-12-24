"""Single-site spin-one matrix units."""

from __future__ import annotations

from abc import abstractmethod
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray

from propaq.basis import Basis, Expansion
from propaq.bits import BitMask
from propaq.math import cos, sin, sqrt


class _MatrixUnit(Basis):
    """Represent a dyad with two-bit ket and bra indices on one site."""

    tensor_bits_per_site = 8

    @property
    @abstractmethod
    def local_dim(self) -> int:
        """Return the fixed local dimension supplied by a concrete basis."""

    def __init__(self, bits: int | BitMask, *, n_units: int | None = None) -> None:
        """Construct a valid single-site dyad.

        Args:
            bits: A packed key or a four-bit mask. The key is row | (column << 2).
            n_units: Must be one. A sized mask can supply this value.

        Raises:
            ValueError: If the site count or either dyad index is invalid.
        """
        super().__init__(bits, n_units=n_units)
        if self.n_units != 1:
            raise ValueError("matrix-unit bases support exactly one site")
        key = self.bits.value
        if (key & 3) >= self.local_dim or (key >> 2) >= self.local_dim:
            raise ValueError("matrix-unit indices must be inside the local space")

    @property
    def n_bits(self) -> int:
        """Return four operator bits per site."""
        return 4 * self.n_units

    @property
    def n_state_bits(self) -> int:
        """Return two reference-state bits per site."""
        return 2 * self.n_units

    def row(self) -> int:
        """Return the ket index of the dyad."""
        return self.bits[0:2].to_int()

    def column(self) -> int:
        """Return the bra index of the dyad."""
        return self.bits[2:4].to_int()

    def product(self, other: Self) -> Self | Literal[0]:
        """Contract the inner indices of two matrix units."""
        if self.column() != other.row():
            return 0
        return self.with_bits(BitMask(self.row() | (other.column() << 2), n_bits=self.n_bits))

    def adjoint(self) -> Self:
        """Exchange the ket and bra indices."""
        return self.with_bits(BitMask(self.column() | (self.row() << 2), n_bits=self.n_bits))

    def weight(self) -> int:
        """Return the one-site support weight of a matrix unit."""
        return 1

    def overlap(self, state: BitMask) -> complex:
        """Return a diagonal matrix element in a valid local reference state."""
        if self.row() != self.column() or self.row() != state.bits.to_int():
            return 0
        return 1

    def conjugate(
        self, generator: Self, angle: float, generator_phase: complex = 1
    ) -> Self | Expansion:
        """Rotate with a phased projector or a Hermitian dyad pair.

        Args:
            generator: A matrix unit in the same local space.
            angle: The angle in exp(-i angle G/2).
            generator_phase: A complex coefficient. An off-diagonal dyad is
                completed with its adjoint. A projector uses the real part.
        """
        identity = 0 * self
        for index in range(self.local_dim):
            identity = identity + self.with_bits(BitMask(index | (index << 2), n_bits=self.n_bits))
        if generator.row() == generator.column():
            theta = angle * generator_phase.real / 2
            unitary = identity + (cos(theta) - 1 - 1j * sin(theta)) * generator
        else:
            scale = sqrt(
                generator_phase.real * generator_phase.real
                + generator_phase.imag * generator_phase.imag
            )
            if scale == 0:
                return self
            phase = generator_phase / scale
            hermitian = phase * generator + phase.conjugate() * generator.adjoint()
            unitary = (
                identity
                - 1j * sin(scale * angle / 2) * hermitian
                + (cos(scale * angle / 2) - 1) * hermitian.product(hermitian)
            )
        return unitary.adjoint().product(self).product(unitary)

    def tensor_product(self) -> tuple[tuple[int, ...], complex]:
        """Offset tensor labels so label zero remains the identity matrix."""
        return (self.bits.value + 1,), 1

    @classmethod
    def local_matrix(cls, label: int) -> NDArray[np.complex128]:
        """Return identity at label zero and a matrix unit at key plus one."""
        dimension = getattr(cls, "local_dim")
        if not isinstance(dimension, int):
            raise TypeError("a concrete matrix-unit local dimension is required")
        if label == 0:
            return np.eye(dimension, dtype=np.complex128)
        matrix = np.zeros((dimension, dimension), dtype=np.complex128)
        if label > 0:
            key = label - 1
            row, column = key & 3, key >> 2
            if row < dimension and column < dimension:
                matrix[row, column] = 1
        return matrix


class SpinOne(_MatrixUnit):
    """Use nine dyads for spin projections +1, 0, and -1.

    Indices 0, 1, and 2 denote these spin projections in that order.
    Keys use row | (column << 2). Reference states are 0, 1, or 2.
    The identity is the sum of the three diagonal dyads.
    Only n_units=1 is supported.
    """

    local_dim = 3
