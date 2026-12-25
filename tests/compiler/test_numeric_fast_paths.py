"""
Exact numeric shortcuts through the general compiled action path.
"""

from __future__ import annotations

import pytest

from propaq import Circuit, Expansion, Pauli, Propagator, Rotation


class UnitPhase(Pauli):
    """
    A numeric action with a constant phase and a signed exponent.
    """

    phase = 1j

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        """
        Scale by an integer power of the phase.
        """
        return self.phase ** (self.bits.to_int() - generator.bits.to_int() - 1) * self


class RealMinusPhase(UnitPhase):
    """
    Use a real phase with period two.
    """

    phase = -1


class RealPlusPhase(UnitPhase):
    """
    Use the constant identity phase.
    """

    phase = 1


class NegativeImaginaryPhase(UnitPhase):
    """
    Use the negative imaginary phase with period four.
    """

    phase = -1j


@pytest.mark.parametrize(
    "basis", [UnitPhase, NegativeImaginaryPhase, RealMinusPhase, RealPlusPhase]
)
def test_unit_phase_powers_preserve_signed_exponents(basis: type[UnitPhase]) -> None:
    """
    Include the signed 64-bit minimum without a floating phase reference.
    """
    prop = Propagator(basis=basis, dtype="complex128", n_threads=1)
    for exponent in (-(1 << 63), -(1 << 53) + 1, -7, -1, 0, 1, 2, 3, 7, (1 << 53) - 1):
        expected = complex(basis.phase) ** (exponent % 4)
        source = basis(exponent + 1 if exponent >= 0 else 0, n_units=32)
        generator = basis(0 if exponent >= 0 else -exponent - 1, n_units=32)
        result = prop.propagate(source, Circuit([Rotation(generator, 0.1)]))
        assert result.terms[source] == expected


class NibbleCount(Pauli):
    """
    Reduce one selected bit in each four-bit field.
    """

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        """
        Scale by the count of selected source bits.
        """
        return self.bits[1::4].count() * self


class SeventhBitAny(Pauli):
    """
    Reduce a stride that does not divide a machine word.
    """

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        """
        Keep a term only when a selected source bit is set.
        """
        return self.bits[3::7].any() * self


@pytest.mark.parametrize("units", [32, 65, 129])
@pytest.mark.parametrize("basis,start,step", [(NibbleCount, 1, 4), (SeventhBitAny, 3, 7)])
def test_strided_reductions_match_direct_bit_selection(
    basis: type[Pauli], start: int, step: int, units: int
) -> None:
    """
    Check masks that cross both full and partial word boundaries.
    """
    prop = Propagator(basis=basis, dtype="complex128", n_threads=1)
    width = 2 * units
    for key in (0, 1, (1 << width) - 1, 1 << (width - 1), (1 << (width - 2)) | 8):
        source = basis(key, n_units=units)
        count = sum((key >> position) & 1 for position in range(start, width, step))
        expected = bool(count) if basis is SeventhBitAny else count
        result = prop.propagate(source, Circuit([Rotation(basis(0, n_units=units), 0.1)]))
        assert result.terms == ({source: complex(expected)} if expected else {})
