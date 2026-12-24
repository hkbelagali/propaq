"""
Real storage keeps precision explicit and rejects imaginary data.
"""

import math

import pytest

from propaq import Circuit, Dirac, Expansion, Majorana, Pauli, Propagator, Rotation


class Alias(Pauli):
    pass


class ComplexAction(Pauli):
    def conjugate(self, generator, angle):
        return 1j * self


class DeclaredReal(ComplexAction):
    coefficient_dtype = "float64"


def test_dtype_hints_are_conservative_when_methods_change():
    assert (
        Pauli.coefficient_dtype
        == Majorana.coefficient_dtype
        == Alias.coefficient_dtype
        == "float64"
    )
    assert Dirac.coefficient_dtype == ComplexAction.coefficient_dtype == "complex128"


@pytest.mark.parametrize("basis, bits, expected", [(Pauli, 2, 1), (Majorana, 3, -1)])
@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128"])
def test_real_and_complex_storage_use_the_same_action(basis, bits, expected, dtype):
    prop = Propagator(basis=basis, dtype=dtype, n_threads=1, pin_threads=False)
    term = basis(bits, n_units=1)
    circuit = Circuit([Rotation(basis(1, n_units=1), 0.7)])
    _, values, _ = prop._inputs(term, circuit)
    assert values.dtype == dtype
    result = prop.expectation_value(term, circuit)
    assert result.expectation_value == pytest.approx(expected * math.cos(0.7), abs=2e-7)


def test_complex_observables_promote_automatic_storage():
    prop = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    term = Pauli(2, n_units=1)
    circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.7)])
    _, real, _ = prop._inputs(term, circuit)
    _, complex_, _ = prop._inputs(1j * term, circuit)
    assert real.dtype == "float64" and complex_.dtype == "complex128"
    result = prop.propagate(1j * term, circuit)
    expected = 1j * Expansion(term.conjugate(Pauli(1, n_units=1), 0.7))
    assert result.terms == pytest.approx(expected.terms)


def test_real_storage_rejects_imaginary_actions():
    prop = Propagator(basis=DeclaredReal, n_threads=1, pin_threads=False)
    term = DeclaredReal(2, n_units=1)
    circuit = Circuit([Rotation(DeclaredReal(1, n_units=1), 0.3)])
    with pytest.raises(RuntimeError, match="complex128"):
        prop.propagate(term, circuit)


def test_real_storage_rejects_imaginary_input_and_mutation():
    module = Pauli.compile()
    term = module.Term([2], 1)
    with pytest.raises(ValueError, match="imaginary"):
        module.TermSum({term: 1j}, dtype="float64")
    values = module.TermSum({term: 1}, dtype="float64")
    with pytest.raises(ValueError, match="imaginary"):
        values.add(term, 1j)
    with pytest.raises(ValueError, match="imaginary"):
        values[term] = 1j
    assert values[term] == 1


@pytest.mark.parametrize("words, units", [([1 << 63], 1), ([1], 0), ([0], 2049)])
def test_raw_terms_reject_bits_outside_their_system(words, units):
    module = Pauli.compile()
    with pytest.raises(ValueError, match="unit count|capacity|basis width"):
        module.TermSum({module.Term(words, units): 1})


def test_runtime_term_sum_checks_width_on_insert_and_lookup():
    module = Pauli.compile()
    values = module.TermSum()
    values.add(module.Term([1], 1), 1)
    assert values.n_units == 1

    with pytest.raises(ValueError, match="basis width"):
        values.add(module.Term([1 << 63], 1), 1)
    with pytest.raises(ValueError, match="basis width"):
        _ = values[module.Term([0, 1], 1)]


class NegativeWeight(Pauli):
    def weight(self):
        return self.bits.count() - 2


class OverflowWeight(Pauli):
    def weight(self):
        return 4294967296


@pytest.mark.parametrize("basis", [NegativeWeight, OverflowWeight])
def test_compiled_weights_do_not_wrap_into_the_native_range(basis):
    prop = Propagator(basis=basis, truncation={"weight": 1}, n_threads=1, pin_threads=False)
    with pytest.raises(RuntimeError, match="compiled.*query"):
        prop.propagate(basis(1, n_units=1), Circuit([]))
