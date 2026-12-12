"""Check binary rotation cutoff rules against a Python reference."""

from collections import defaultdict
from math import cos, exp, sin
from random import Random

import pytest

from propaq import (
    BitMask,
    Circuit,
    CoefficientTruncator,
    Expansion,
    Majorana,
    Pauli,
    Propagator,
    Rotation,
    UniformNoiseModel,
    WeightTruncator,
)


def _apply_rotation(terms, generator, angle, coefficient_cutoff, weight_cutoff):
    pairs = {}
    for term, coefficient in terms.items():
        partner = term.with_bits(term.bits ^ generator.bits)
        key = min(term.bits.value, partner.bits.value)
        pairs.setdefault(key, (term, partner))

    output = defaultdict(complex)
    for first, second in pairs.values():
        if first == second:
            output[first] += terms[first]
            continue
        branches = []
        keep_pair = False
        for source, partner in ((first, second), (second, first)):
            coefficient = terms.get(source, 0)
            if coefficient == 0:
                continue
            diagonal_factor, branch_factor = _rotation_factors(source, partner, generator, angle)
            output[source] += coefficient * diagonal_factor
            if abs(branch_factor) < 1e-9:
                continue
            branch = coefficient * branch_factor
            branches.append((partner, branch))
            keep_pair |= abs(branch) >= coefficient_cutoff and partner.weight() <= weight_cutoff
        if keep_pair:
            for target, coefficient in branches:
                output[target] += coefficient
    return {term: coefficient for term, coefficient in output.items() if coefficient != 0}


def _rotation_factors(source, partner, generator, angle):
    if source.commutes(generator):
        return 1.0, 0.0
    product = source.product(generator)
    phase = product.terms.get(partner, 0)
    sign = (-1j * phase).real
    if abs(abs(sign) - 1.0) > 1e-12:
        raise AssertionError("anticommuting basis products must have unit imaginary phase")
    return cos(angle), sign * sin(angle)


def _python_reference(observable, circuit, coefficient_cutoff, weight_cutoff, damping):
    terms = {
        term: coefficient
        for term, coefficient in observable.items()
        if abs(coefficient) >= coefficient_cutoff and term.weight() <= weight_cutoff
    }
    for layer in reversed(circuit.layers):
        if damping is not None:
            terms = {
                term: coefficient * exp(-damping * term.weight())
                for term, coefficient in terms.items()
            }
            terms = {
                term: coefficient
                for term, coefficient in terms.items()
                if abs(coefficient) >= coefficient_cutoff and term.weight() <= weight_cutoff
            }
        for gate in reversed(layer):
            terms = _apply_rotation(
                terms,
                gate.generator,
                gate.angle,
                coefficient_cutoff,
                weight_cutoff,
            )
    return terms


def _assert_backend_matches(propagator, observable, circuit, expected, coefficient_cutoff):
    actual = propagator.propagate(observable, circuit)
    assert actual.terms.keys() == expected.keys()
    for term, coefficient in expected.items():
        assert actual.terms[term] == pytest.approx(coefficient, rel=0.0, abs=1e-12)

    state = BitMask(
        0,
        n_bits=observable.basis.state_bits_per_unit() * observable.n_units,
    )
    expected_value = sum(
        coefficient * term.overlap(state) for term, coefficient in expected.items()
    )
    result = propagator.expectation_value(observable, circuit, initial_state=0)
    assert result.expectation_value == pytest.approx(expected_value, rel=0.0, abs=1e-12)
    assert result.n_terms[-1] == len(expected)
    assert result.terms_below_cutoff == sum(
        abs(coefficient) < coefficient_cutoff for coefficient in expected.values()
    )


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("threads", [1, 4])
def test_binary_rotation_cutoff_matches_pair_reference(basis, threads):
    source, first_partner = basis(2, n_units=2), basis(3, n_units=2)
    second_source, second_partner = basis(8, n_units=2), basis(9, n_units=2)
    observable = (
        0.5 * source
        + 8.0 * first_partner
        + 0.2 * second_source
        + 0.2 * second_partner
        + 0.7 * source
    )
    gates = [
        Rotation(basis(1, n_units=2), 0.05),
        Rotation(basis(4, n_units=2), 0.19),
    ]
    circuit = Circuit([[gates[0], gates[1]]])
    coefficient_cutoff = 0.1
    weight_cutoff = 1
    damping = 0.13
    expected = _python_reference(
        observable,
        circuit,
        coefficient_cutoff,
        weight_cutoff,
        damping,
    )
    propagator = Propagator(
        basis=basis,
        noise=UniformNoiseModel(damping),
        truncation=[WeightTruncator(weight_cutoff), CoefficientTruncator(coefficient_cutoff)],
        n_threads=threads,
        pin_threads=False,
    )
    actual = propagator.propagate(observable, circuit)
    assert actual.terms.keys() == expected.keys()
    for term, coefficient in expected.items():
        assert actual.terms[term] == pytest.approx(coefficient, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("threads", [1, 4])
def test_pair_cutoff_hand_cases(basis, threads):
    generator = basis(1, n_units=1)
    source = basis(2, n_units=1)
    partner = source.with_bits(source.bits ^ generator.bits)

    cases = [
        (0.01, {source: 1.0}, {source: 1.0}),
        (0.05, {source: 0.2, partner: 0.2}, {source: 0.2, partner: 0.2}),
        (0.1, {source: 0.2, partner: 8.0}, None),
    ]
    for angle, input_terms, expected_terms in cases:
        observable = Expansion(input_terms, basis=basis, n_units=1)
        circuit = Circuit([Rotation(generator, angle)])
        expected = _python_reference(observable, circuit, 0.1, 4, None)
        if expected_terms is not None:
            cosine = cos(angle)
            expected = {term: coefficient * cosine for term, coefficient in expected_terms.items()}
        propagator = Propagator(
            basis=basis,
            truncation=[WeightTruncator(4), CoefficientTruncator(0.1)],
            n_threads=threads,
            pin_threads=False,
        )
        _assert_backend_matches(propagator, observable, circuit, expected, 0.1)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("threads", [1, 4])
def test_identity_commuting_and_near_pi_rotations(basis, threads):
    source = basis(2, n_units=2)
    cases = [
        (basis(0, n_units=2), 0.37, {source: 0.8}, {source: 0.8}),
        (basis(1, n_units=2), 0.37, {basis(1, n_units=2): -0.6}, {basis(1, n_units=2): -0.6}),
        (basis(1, n_units=2), 3.141592653589793, {source: 0.8}, {source: -0.8}),
    ]
    for generator, angle, input_terms, expected in cases:
        observable = Expansion(input_terms, basis=basis, n_units=2)
        circuit = Circuit([Rotation(generator, angle)])
        propagator = Propagator(
            basis=basis,
            truncation=CoefficientTruncator(0.1),
            n_threads=threads,
            pin_threads=False,
        )
        _assert_backend_matches(propagator, observable, circuit, expected, 0.1)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("threads", [1, 4])
def test_weight_cutoff_rejects_a_novel_high_weight_partner(basis, threads):
    source = basis(1, n_units=2)
    generator_bits = 6 if basis is Pauli else 4
    generator = basis(generator_bits, n_units=2)
    partner = source.with_bits(source.bits ^ generator.bits)
    assert source.weight() <= 1 < partner.weight()
    assert not source.commutes(generator)
    observable = Expansion({source: 1.0}, basis=basis, n_units=2)
    circuit = Circuit([Rotation(generator, 0.2)])
    expected = {source: cos(0.2)}
    propagator = Propagator(
        basis=basis,
        truncation=[WeightTruncator(1), CoefficientTruncator(0.1)],
        n_threads=threads,
        pin_threads=False,
    )
    _assert_backend_matches(propagator, observable, circuit, expected, 0.1)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("threads", [1, 4])
def test_seeded_rotation_layers_match_pair_reference(basis, threads):
    rng = Random(73)
    n_units = 3
    values = {}
    for bits in rng.sample(range(1 << (basis.bits_per_unit() * n_units)), 12):
        term = basis(bits, n_units=n_units)
        values[term] = rng.choice((-2.0, -0.3, 0.2, 1.7))
    observable = Expansion(values, basis=basis, n_units=n_units)
    generator_bits = (1, 2, 4, 8, 16, 32)
    angles = (-0.21, -0.13, -0.04, 0.02, 0.07, 0.18, 0.3, 2.8)
    rotations = [
        Rotation(basis(rng.choice(generator_bits), n_units=n_units), rng.choice(angles))
        for _ in range(12)
    ]
    circuit = Circuit([rotations[:3], rotations[3:6], rotations[6:9], rotations[9:]])
    coefficient_cutoff = 0.12
    weight_cutoff = 3
    damping = 0.07
    expected = _python_reference(
        observable,
        circuit,
        coefficient_cutoff,
        weight_cutoff,
        damping,
    )
    propagator = Propagator(
        basis=basis,
        noise=UniformNoiseModel(damping),
        truncation=[WeightTruncator(weight_cutoff), CoefficientTruncator(coefficient_cutoff)],
        n_threads=threads,
        pin_threads=False,
    )
    _assert_backend_matches(propagator, observable, circuit, expected, coefficient_cutoff)
