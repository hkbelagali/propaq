"""
Check configured Weyl bases against independent qudit matrices.
"""

import itertools

import numpy as np
import pytest
from scipy.linalg import expm

from propaq import (
    BitMask,
    Circuit,
    Expansion,
    Parameter,
    Propagator,
    Rotation,
    SurrogatePropagator,
    Weyl,
)


def matrix(term):
    dimension = term.dimension
    value = np.ones((1, 1), dtype=complex)
    for site in reversed(range(term.n_units)):
        a, b = term.x(site), term.z(site)
        local = np.zeros((dimension, dimension), dtype=complex)
        for state in range(dimension):
            phase = np.pi * (dimension + 1) * a * b / dimension
            phase += 2 * np.pi * b * state / dimension
            local[(state + a) % dimension, state] = np.exp(1j * phase)
        value = np.kron(value, local)
    return value


def dense(value, basis, n_units):
    return sum(
        (coefficient * matrix(term) for term, coefficient in Expansion(value).items()),
        np.zeros((basis.dimension**n_units,) * 2, dtype=complex),
    )


@pytest.mark.parametrize("dimension", [2, 3, 4, 5, 6, 8])
def test_local_algebra_and_matrices(dimension):
    basis = Weyl.for_dimension(dimension)
    assert basis is Weyl.for_dimension(dimension)
    terms = [
        basis(a | (b << basis.digit_bits), n_units=1)
        for a in range(dimension)
        for b in range(dimension)
    ]
    for a, b in itertools.product(terms, repeat=2):
        np.testing.assert_allclose(dense(a.product(b), basis, 1), matrix(a) @ matrix(b), atol=3e-12)
        assert a.commutes(b) == np.allclose(matrix(a) @ matrix(b), matrix(b) @ matrix(a))
    for term in terms:
        expected = matrix(term)
        np.testing.assert_allclose(dense(term.adjoint(), basis, 1), expected.conj().T, atol=3e-12)
        np.testing.assert_allclose(basis.local_matrix(term.bits.value), expected, atol=3e-12)
        np.testing.assert_allclose(
            np.linalg.matrix_power(expected, dimension), np.eye(dimension), atol=3e-12
        )
        for state in range(dimension):
            assert term.overlap(BitMask(state, n_bits=basis.digit_bits)) == pytest.approx(
                expected[state, state], abs=3e-12
            )


@pytest.mark.parametrize("dimension", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("threads", [1, 2])
def test_multisite_compiled_rotations(dimension, threads):
    basis = Weyl.for_dimension(dimension)
    n_units = 2
    width = basis.bits_per_unit()
    first = basis(1 | (1 << (width + basis.digit_bits)), n_units=n_units)
    second = basis((1 << basis.digit_bits) | (1 << width), n_units=n_units)
    observable = first + first.adjoint() + 0.3 * (second + second.adjoint())
    circuit = Circuit(
        [
            Rotation(first, 0.71, generator_phase=0.7 + 0.4j),
            Rotation(second, -0.32, generator_phase=-1j),
        ]
    )
    target = dense(observable, basis, n_units)
    for layer in reversed(circuit.layers):
        for gate in reversed(layer):
            g = matrix(gate.generator)
            h = (gate.generator_phase * g + gate.generator_phase.conjugate() * g.conj().T) / 2
            unitary = expm(-0.5j * gate.angle * h)
            target = unitary.conj().T @ target @ unitary
    eager = observable
    for layer in reversed(circuit.layers):
        for gate in reversed(layer):
            eager = sum(
                (
                    c * t.conjugate(gate.generator, gate.angle, gate.generator_phase)
                    for t, c in Expansion(eager).items()
                ),
                0,
            )
    np.testing.assert_allclose(dense(eager, basis, n_units), target, atol=5e-12)
    propagator = Propagator(basis=basis, n_threads=threads, pin_threads=False)
    actual = propagator.propagate(observable, circuit)
    np.testing.assert_allclose(dense(actual, basis, n_units), target, atol=5e-12)
    for digits in [(0, 0), (dimension - 1, 1)]:
        packed = digits[0] | (digits[1] << basis.digit_bits)
        index = digits[0] + dimension * digits[1]
        value = propagator.expectation_value(
            observable, circuit, initial_state=packed
        ).expectation_value
        assert value == pytest.approx(target[index, index].real, abs=5e-12)


@pytest.mark.parametrize("dimension", [2, 3, 4, 5])
def test_symbolic_roundtrip_and_dimension_isolation(dimension, tmp_path):
    basis = Weyl.for_dimension(dimension)
    observable = basis(1 << basis.digit_bits, n_units=1)
    observable = observable + observable.adjoint()
    generator = basis(1, n_units=1)
    circuit = Circuit([Rotation(generator, Parameter(0), generator_phase=0.7 + 0.4j)])
    builder = SurrogatePropagator(basis=basis, n_threads=1)
    model = builder.build(observable, circuit, initial_state=dimension - 1)
    path = tmp_path / "model.bin"
    model.save(str(path))
    restored = builder.load(path)
    g = matrix(generator)
    h = ((0.7 + 0.4j) * g + (0.7 - 0.4j) * g.conj().T) / 2
    for angle in [0, 0.3, -0.9]:
        u = expm(-0.5j * angle * h)
        expected = (u.conj().T @ dense(observable, basis, 1) @ u)[dimension - 1, dimension - 1].real
        assert model.evaluate([angle]) == pytest.approx(expected, abs=5e-12)
        assert restored.evaluate([angle]) == pytest.approx(expected, abs=5e-12)
    term_path = tmp_path / "terms.bin"
    observable.save(term_path)
    restored_terms = basis.load_terms(term_path)
    np.testing.assert_allclose(dense(restored_terms, basis, 1), dense(observable, basis, 1))
    other = Weyl.for_dimension(dimension + 1)
    assert basis.compile().source_hash != other.compile().source_hash
    with pytest.raises((ValueError, RuntimeError, OSError)):
        other.load_terms(term_path)


@pytest.mark.parametrize("dimension", [None, True, False, 0, 1, -1, 2.0, "3"])
def test_dimension_is_explicit_and_validated(dimension):
    with pytest.raises(ValueError, match="dimension"):
        Weyl.for_dimension(dimension)


def test_unconfigured_basis_is_rejected():
    with pytest.raises(TypeError, match="for_dimension"):
        Weyl(0, n_units=1)
    with pytest.raises(TypeError, match="for_dimension"):
        Propagator(basis=Weyl)


@pytest.mark.parametrize("dimension", [3, 5, 6])
def test_unused_digits_are_rejected(dimension):
    basis = Weyl.for_dimension(dimension)
    for key in [dimension, dimension << basis.digit_bits]:
        with pytest.raises(ValueError, match="exponents"):
            basis(key, n_units=1)
        np.testing.assert_array_equal(basis.local_matrix(key), np.zeros((dimension, dimension)))
    term = basis(0, n_units=2)
    p = Propagator(basis=basis, n_threads=1, pin_threads=False)
    s = SurrogatePropagator(basis=basis, n_threads=1)
    for state in [dimension, dimension << basis.digit_bits, -1, True, 1 << (2 * basis.digit_bits)]:
        with pytest.raises(ValueError):
            p.expectation_value(term, Circuit([]), initial_state=state)
        with pytest.raises(ValueError):
            s.build(term, Circuit([]), initial_state=state)


def test_multiword_layout():
    basis = Weyl.for_dimension(5)
    term = basis(1 << (basis.bits_per_unit() * 11), n_units=12)
    assert term.n_bits == 72
    p = Propagator(basis=basis, n_threads=2, pin_threads=False)
    actual = p.propagate(term, Circuit([Rotation(term, 0.5)]))
    assert actual.terms == Expansion(term).terms


@pytest.mark.parametrize("dimension", [5, 6, 8])
def test_hybrid_readout_with_labels_across_words(dimension):
    qtn = pytest.importorskip("quimb.tensor")
    from propaq import hybrid_expectation_value
    from propaq.propagators._backend import to_backend

    basis = Weyl.for_dimension(dimension)
    width = basis.bits_per_unit()
    local = (dimension - 1) | ((dimension - 1) << basis.digit_bits)
    term = basis((local << (10 * width)) | ((1 << basis.digit_bits) << (11 * width)), n_units=12)
    observable = term + term.adjoint()
    rng = np.random.default_rng(19)
    vectors = []
    expected = 1 + 0j
    for site in range(12):
        vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        vector /= np.linalg.norm(vector)
        vectors.append(vector)
        label = (term.bits.value >> (site * width)) & ((1 << width) - 1)
        local_term = basis(label, n_units=1)
        expected *= np.vdot(vector, matrix(local_term) @ vector)
    state = qtn.MPS_product_state(vectors)
    assert hybrid_expectation_value(observable, state) == pytest.approx(
        2 * expected.real, abs=3e-12
    )
    module = basis.compile()
    compiled_terms = to_backend(observable, module)
    assert hybrid_expectation_value(compiled_terms, state, basis=module) == pytest.approx(
        2 * expected.real, abs=3e-12
    )


def test_hybrid_reports_its_local_label_limit():
    qtn = pytest.importorskip("quimb.tensor")
    from propaq import hybrid_expectation_value

    basis = Weyl.for_dimension(17)
    state = qtn.MPS_product_state([np.eye(17)[0]])
    with pytest.raises(ValueError, match="8 bits"):
        hybrid_expectation_value(basis(0, n_units=1), state)


@pytest.mark.parametrize("dimension", [2, 4, 5, 6])
def test_weight_cutoffs_and_compiled_basis_damping(dimension):
    from propaq import BasisNoise, WeightTruncator

    basis = Weyl.for_dimension(dimension)
    identity = basis(0, n_units=1)
    clock = basis(1 << basis.digit_bits, n_units=1)
    observable = identity + clock + clock.adjoint()
    filtered = Propagator(
        basis=basis, truncation=WeightTruncator(0), n_threads=1, pin_threads=False
    )
    assert filtered.expectation_value(observable, Circuit([])).expectation_value == pytest.approx(1)
    damped = Propagator(basis=basis, noise=BasisNoise(0.2), n_threads=1, pin_threads=False)
    assert damped.expectation_value(observable, Circuit([[]])).expectation_value == pytest.approx(
        2.6
    )
