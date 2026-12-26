"""
Commutation mask proofs and conservative fallback for arbitrary actions.
"""

import pytest

from propaq import BitMask, Circuit, Dirac, Expansion, Majorana, Pauli, Propagator, Rotation
from propaq.compiler.passes.analysis import unchanged_predicate


class NonlinearParity(Pauli):
    def commutes(self, other):
        return (self.bits & (self.bits >> 1)).count() % 2 == 0


class HigherModulus(Pauli):
    def commutes(self, other):
        return self.bits.count() % 4 == 0


class VariableWidth(Pauli):
    def commutes(self, other):
        mask = BitMask(0, n_bits=self.bits.count())
        return mask.n_bits % 2 == 0


class AffineParity(Pauli):
    def commutes(self, other):
        return (self.bits ^ other.bits).count() % 2 == 0


@pytest.mark.parametrize("basis", [Pauli, Majorana, AffineParity])
def test_affine_unchanged_predicates_are_proven(basis):
    assert unchanged_predicate(basis.ir()) is not None


@pytest.mark.parametrize("basis", [Dirac, NonlinearParity, HigherModulus, VariableWidth])
def test_unproven_actions_keep_the_general_scan(basis):
    assert unchanged_predicate(basis.ir()) is None


def test_affine_offset_falls_back_when_zero_is_changed():
    prop = Propagator(basis=AffineParity, n_threads=1, pin_threads=False)
    observable = Expansion({AffineParity(bits, n_units=2): bits + 1 for bits in range(16)})
    for bits in (1, 3, 7, 15):
        generator = AffineParity(bits, n_units=2)
        circuit = Circuit([Rotation(generator, 0.37)])
        expected = sum(
            (
                coefficient * term.conjugate(generator, 0.37)
                for term, coefficient in observable.items()
            ),
            0,
        )
        result = prop.propagate(observable, circuit)
        assert result.terms == pytest.approx(expected.terms, abs=1e-12)


class BooleanAction(Pauli):
    def conjugate(self, generator, angle):
        return self.commutes(generator) * self


def test_boolean_coefficients_compile_without_narrowing():
    prop = Propagator(basis=BooleanAction, n_threads=1, pin_threads=False)
    observable = BooleanAction(2, n_units=1)
    for bits, expected in [(1, {}), (2, {observable: 1})]:
        result = prop.propagate(
            observable, Circuit([Rotation(BooleanAction(bits, n_units=1), 0.3)])
        )
        assert result.terms == expected


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("n_units", [4, 36, 70])
def test_lowered_programs_keep_the_proven_mask(basis, n_units):
    # Lowering rewrites popcounts to strided counts. The mask must survive it.
    from propaq.compiler.runtime import CompiledModule

    program = CompiledModule(basis).program(n_units)
    assert program.commutation_mask_address is not None
