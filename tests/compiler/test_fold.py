"""Closed-form index masks preserve binary linear predicates."""

import random

import pytest

from propaq import Circuit, Expansion, Majorana, Pauli, Propagator, Rotation
from propaq.compiler.codegen.rust import _expression, emit_rust
from propaq.compiler.passes.analysis import unchanged_fold
from propaq.compiler.passes.fold import linear_mask


class PrefixFold(Pauli):
    def commutes(self, other):
        return ((self.bits.prefix_parity() | other.bits) ^ (self.bits >> 1)).count() % 2 == 0


class SlicePrefix(Pauli):
    def commutes(self, other):
        return (self.bits[1::2].prefix_parity() & other.bits[0::2]).count() % 2 == 0


class UnsupportedStride(Pauli):
    def commutes(self, other):
        return (self.bits[0::3].count() + other.bits.count() * 0) % 2 == 0


@pytest.mark.parametrize("basis", [Pauli, Majorana, PrefixFold, SlicePrefix])
def test_linear_masks_do_not_probe_individual_bits(basis):
    algebra = basis.ir()
    assert linear_mask(algebra, unchanged_fold(algebra), _expression) is not None
    assert "for bit in 0.." not in emit_rust(algebra)


def test_unsupported_transposes_retain_the_proven_probe_fallback():
    algebra = UnsupportedStride.ir()
    predicate = unchanged_fold(algebra)
    assert predicate is not None
    assert linear_mask(algebra, predicate, _expression) is None
    assert "for bit in 0.." in emit_rust(algebra)


@pytest.mark.parametrize("basis", [PrefixFold, SlicePrefix, UnsupportedStride])
def test_index_masks_match_eager_at_word_boundaries(basis):
    rng = random.Random(59)
    prop = Propagator(basis=basis, n_threads=1, pin_threads=False)
    for units in (1, 3, 32, 33, 65):
        width = 2 * units
        observable = Expansion(
            {basis(rng.getrandbits(width), n_units=units): rng.uniform(-1, 1) for _ in range(512)}
        )
        for bits in (0, rng.getrandbits(width), rng.getrandbits(width)):
            generator = basis(bits, n_units=units)
            expected = {}
            for term, coeff in observable.items():
                for child, factor in Expansion(term.conjugate(generator, 0.37)).items():
                    expected[child] = expected.get(child, 0) + coeff * factor
            expected = Expansion(expected, basis=basis, n_units=units)
            actual = prop.propagate(observable, Circuit([Rotation(generator, 0.37)]))
            assert actual.terms == pytest.approx(expected.terms, abs=1e-10)
