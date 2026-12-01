"""Count bit projections without packing their selected positions."""

import random

import pytest

from propaq import Basis, Circuit, Expansion, Pauli, Propagator, Rotation
from propaq.compiler.codegen.rust import _emit_function, _emit_kernel
from propaq.compiler.passes.analysis import hoist_gate_values, optimize_function


class Projection(Pauli):
    def conjugate(self, generator, angle):
        return ((self.bits[0::2] ^ generator.bits[1::2]) & ~generator.bits[1::2]).count() * self


class OddWidth(Basis):
    @property
    def n_bits(self):
        return 3 * self.n_units

    def product(self, other):
        return self.with_bits(self.bits ^ other.bits)

    def adjoint(self):
        return self

    def weight(self):
        return self.bits.count()

    def overlap(self, state):
        return 1

    def conjugate(self, generator, angle):
        return self.bits[0::2].count() * self


def kernel(basis):
    algebra = basis.ir()
    function = next(fn for fn in algebra.functions if fn.name == "conjugate")
    return _emit_kernel(hoist_gate_values(function, algebra=algebra)[0])


def test_projection_fusion_requires_compatible_even_widths():
    assert "count_stride" in kernel(Pauli)
    assert "count_stride" not in kernel(OddWidth)


def test_observable_queries_reduce_selected_lanes_directly():
    algebra = Pauli.ir()
    code = {
        fn.name: _emit_function(optimize_function(fn, algebra=algebra)) for fn in algebra.functions
    }
    assert "count_stride" in code["weight"]
    assert "any_stride" in code["overlap"]


@pytest.mark.parametrize("basis", [Projection, OddWidth])
def test_projected_counts_match_eager_across_word_boundaries(basis):
    rng = random.Random(72)
    prop = Propagator(basis=basis, n_threads=1, pin_threads=False)
    for units in (1, 31, 32, 33, 63, 64, 65, 129):
        width = basis(0, n_units=units).n_bits
        generator = basis(rng.getrandbits(width), n_units=units)
        observable = Expansion({basis(rng.getrandbits(width), n_units=units): 1 for _ in range(4)})
        expected = sum((term.conjugate(generator, 0.4) for term in observable.terms), 0)
        actual = prop.propagate(observable, Circuit([Rotation(generator, 0.4)]))
        assert actual.terms == Expansion(expected, basis=basis, n_units=units).terms
