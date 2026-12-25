"""
Independent dense checks of public algebra and compiled propagation.
"""

import itertools
import random

import numpy as np
import pytest
from scipy.linalg import expm

from propaq import BitMask, Circuit, Dirac, Expansion, Majorana, Pauli, Propagator, Rotation

IDENTITY = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)


def site_matrix(local, site, n):
    value = np.ones((1, 1), dtype=complex)
    for i in reversed(range(n)):
        value = np.kron(value, local if i == site else IDENTITY)
    return value


def dense(term):
    n, bits = term.n_units, term.bits.value
    value = np.eye(2**n, dtype=complex)
    if type(term) is Pauli:
        for site in range(n):
            value = value @ site_matrix([IDENTITY, X, Z, Y][(bits >> (2 * site)) & 3], site, n)
        return value
    if type(term) is Majorana:
        for mode in range(2 * n):
            if (bits >> mode) & 1:
                gamma = site_matrix(X if mode % 2 == 0 else Y, mode // 2, n)
                for site in range(mode // 2):
                    gamma = gamma @ site_matrix(Z, site, n)
                value = value @ gamma
        return (1j ** ((bits.bit_count() >> 1) & 1)) * value
    for site in range(n):
        annihilate = site_matrix(np.array([[0, 1], [0, 0]], dtype=complex), site, n)
        for lower in range(site):
            annihilate = annihilate @ site_matrix(Z, lower, n)
        if (bits >> (2 * site)) & 1:
            value = value @ annihilate.conj().T
        if (bits >> (2 * site + 1)) & 1:
            value = value @ annihilate
    return value


def dense_expansion(terms, n):
    return sum(
        (c * dense(t) for t, c in Expansion(terms).items()), np.zeros((2**n, 2**n), dtype=complex)
    )


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac])
def test_hybrid_expansion_matches_dense(basis):
    qtn = pytest.importorskip("quimb.tensor")
    from propaq import hybrid_expectation_value

    n = 3
    rng = np.random.default_rng(5)
    state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    state /= np.linalg.norm(state)
    # MPS site zero is the first tensor axis.
    mps = qtn.MatrixProductState.from_dense(
        state.reshape((2,) * n).transpose().ravel(), dims=[2] * n
    )
    for bits in range(4**n):
        term = basis(bits, n_units=n)
        observable = Expansion(term) + Expansion(term).adjoint()
        expected = np.vdot(state, dense_expansion(observable, n) @ state)
        assert hybrid_expectation_value(observable, mps) == pytest.approx(expected.real)


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac])
def test_algebra_against_dense(basis):
    n = 2
    terms = [basis(bits, n_units=n) for bits in range(4**n)]
    matrices = [dense(t) for t in terms]
    for i, j in itertools.product(range(len(terms)), repeat=2):
        assert np.allclose(
            dense_expansion(terms[i].product(terms[j]), n), matrices[i] @ matrices[j]
        )
    for term, matrix in zip(terms, matrices):
        assert np.allclose(dense_expansion(term.adjoint(), n), matrix.conj().T)
        for state in range(2**n):
            assert term.overlap(BitMask(state, n_bits=n)) == pytest.approx(matrix[state, state])


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac])
def test_eager_gate_action_against_dense(basis):
    n = 3
    rng = random.Random(29)
    for _ in range(12):
        observable = basis(rng.randrange(4**n), n_units=n)
        generator = basis(rng.randrange(1, 4**n), n_units=n)
        angle = rng.uniform(-2, 2)
        g = dense(generator)
        if basis is Dirac and not np.allclose(g, g.conj().T):
            g = g + g.conj().T
        u = expm(-0.5j * angle * g)
        assert np.allclose(
            dense_expansion(observable.conjugate(generator, angle), n),
            u.conj().T @ dense(observable) @ u,
            atol=1e-12,
        )


@pytest.fixture(scope="module", params=[Pauli, Majorana, Dirac])
def compiled(request):
    basis = request.param
    return basis, Propagator(basis=basis, n_threads=1, pin_threads=False)


def test_compiled_propagation_against_dense(compiled):
    basis, propagator = compiled
    n = 3
    rng = random.Random(4)
    observable = sum(
        (rng.uniform(-1, 1) * basis(rng.randrange(4**n), n_units=n) for _ in range(5)), 0
    )
    circuit = Circuit(
        [
            Rotation(basis(rng.randrange(1, 4**n), n_units=n), rng.uniform(-1.5, 1.5))
            for _ in range(5)
        ]
    )
    expected = dense_expansion(observable, n)
    for layer in reversed(circuit.layers):
        for rotation in reversed(layer):
            g = dense(rotation.generator)
            if basis is Dirac and not np.allclose(g, g.conj().T):
                g = g + g.conj().T
            u = expm(-0.5j * rotation.angle * g)
            expected = u.conj().T @ expected @ u
    output = propagator.propagate(observable, circuit)
    assert np.allclose(dense_expansion(output, n), expected, atol=1e-11)


def test_compiled_expectation_and_threads(compiled):
    basis, propagator = compiled
    n = 3
    t = basis(9, n_units=n)
    observable = Expansion(t) + Expansion(t).adjoint()
    circuit = Circuit(
        [Rotation(basis(g, n_units=n), a) for g, a in [(9, 0.3), (15, -0.7), (33, 0.4)]]
    )
    result = propagator.propagate(observable, circuit)
    matrix = dense_expansion(result, n)
    parallel = Propagator(basis=basis, n_threads=2, pin_threads=False)
    for state in (0, 1, 3):
        expected = matrix[state, state].real
        assert propagator.expectation_value(
            observable, circuit, initial_state=state
        ).expectation_value == pytest.approx(expected, abs=1e-11)
        assert parallel.expectation_value(
            observable, circuit, initial_state=state
        ).expectation_value == pytest.approx(expected, abs=1e-11)


def test_compiled_actions_cross_word_boundaries(compiled):
    basis, propagator = compiled
    n = 65
    observable = basis(3, n_units=n) + 0.3 * basis(3 << 128, n_units=n)
    generators = [1 | (2 << 128), 3 | (3 << 128)]
    circuit = Circuit([Rotation(basis(g, n_units=n), a) for g, a in zip(generators, [0.6, -0.4])])
    expected = Expansion(observable)
    for layer in reversed(circuit.layers):
        for rotation in reversed(layer):
            evolved = Expansion(basis=basis, n_units=n)
            for term, coeff in expected.items():
                evolved = evolved + coeff * Expansion(
                    term.conjugate(rotation.generator, rotation.angle)
                )
            expected = evolved
    got = propagator.propagate(observable, circuit)
    assert set(got.terms) == set(expected.terms)
    for term, coeff in expected.items():
        assert got.terms[term] == pytest.approx(coeff, abs=1e-12)


def test_propagation_uses_compiled_algebra_without_python_callbacks(compiled, monkeypatch):
    basis, propagator = compiled
    observable = basis(3, n_units=2)
    generator = basis(9, n_units=2)
    circuit = Circuit([Rotation(generator, 0.3)])
    expected = sum(
        coeff * term.overlap(BitMask(1, n_bits=2))
        for term, coeff in Expansion(observable.conjugate(generator, 0.3)).items()
    )

    def fail(*args):
        pytest.fail("propagation called a Python algebra method")

    for name in ("product", "adjoint", "weight", "overlap", "conjugate"):
        monkeypatch.setattr(basis, name, fail)
    got = propagator.expectation_value(observable, circuit, initial_state=1)
    assert got.expectation_value == pytest.approx(expected)


def test_dirac_exact_particle_cutoff():
    from propaq import WeightTruncator

    n = 4
    observable = Dirac(3, n_units=n) + 0.7 * Dirac(12, n_units=n)
    circuit = Circuit(
        [
            Rotation(Dirac(g, n_units=n), a)
            for g, a in [(3, -0.2), (9, 0.7), (15, 0.9), (36, -0.4), (165, 0.3), (39, 1.1)]
        ]
    )
    exact = Propagator(basis=Dirac, n_threads=1, pin_threads=False)
    matrix = dense_expansion(observable, n)
    for layer in reversed(circuit.layers):
        for rotation in reversed(layer):
            g = dense(rotation.generator)
            if not np.allclose(g, g.conj().T):
                g = g + g.conj().T
            u = expm(-0.5j * rotation.angle * g)
            matrix = u.conj().T @ matrix @ u
    for particles in range(n + 1):
        cutoff = Propagator(
            basis=Dirac, truncation=WeightTruncator(particles), n_threads=1, pin_threads=False
        )
        for state in range(1 << n):
            if state.bit_count() != particles:
                continue
            a = exact.expectation_value(observable, circuit, initial_state=state)
            b = cutoff.expectation_value(observable, circuit, initial_state=state)
            assert a.expectation_value == pytest.approx(matrix[state, state].real, abs=1e-12)
            assert b.expectation_value == pytest.approx(a.expectation_value, abs=1e-12)
        assert all(
            t.weight() <= particles for t, _ in cutoff.propagate(observable, circuit).items()
        )
