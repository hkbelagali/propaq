"""
Cached projections retain their proved logical widths.
"""

import random

import pytest

from propaq import Circuit, Expansion, Pauli, Propagator, Rotation


class Packed(Pauli):
    def conjugate(self, generator, angle):
        packed = generator.bits[1::2]
        return (self.bits[0::2] & packed).count() * self


class Shorter(Pauli):
    def conjugate(self, generator, angle):
        packed = generator.bits[2::2]
        return (self.bits[2::2] & packed).count() * self


@pytest.mark.parametrize("basis", [Packed, Shorter])
def test_cached_masks_match_eager_with_affine_and_empty_widths(basis):
    rng = random.Random(61)
    prop = Propagator(basis=basis, n_threads=1, pin_threads=False)
    for units in (1, 2, 31, 32, 33, 64, 65):
        generator = basis(rng.getrandbits(2 * units), n_units=units)
        observable = Expansion(
            {basis(rng.getrandbits(2 * units), n_units=units): 1 for _ in range(8)}
        )
        expected = sum((term.conjugate(generator, 0.4) for term in observable.terms), 0)
        actual = prop.propagate(observable, Circuit([Rotation(generator, 0.4)]))
        assert actual.terms == Expansion(expected, basis=basis, n_units=units).terms
