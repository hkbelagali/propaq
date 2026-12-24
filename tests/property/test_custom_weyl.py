"""
Custom Weyl algebra and compiled propagation against independent matrices.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from propaq import BitMask, Circuit, Expansion, Parameter, Propagator, Rotation, SurrogatePropagator
from tests.basis_examples import Weyl


def matrix(term):
    shift = np.roll(np.eye(4), 1, axis=0)
    clock = np.diag(1j ** np.arange(4))
    output = np.ones((1, 1), dtype=complex)
    for site in reversed(range(term.n_units)):
        x = (term.bits.value >> (4 * site)) & 3
        z = (term.bits.value >> (4 * site + 2)) & 3
        local = np.exp(1j * np.pi * x * z / 4) * np.linalg.matrix_power(shift, x)
        output = np.kron(output, local @ np.linalg.matrix_power(clock, z))
    return output


def expansion_matrix(expansion):
    return sum(coefficient * matrix(term) for term, coefficient in Expansion(expansion).items())


def test_custom_algebra_matches_matrices():
    terms = [Weyl(key, n_units=1) for key in range(16)]
    for left in terms:
        np.testing.assert_allclose(
            expansion_matrix(left.adjoint()), matrix(left).conj().T, atol=1e-13
        )
        for state in range(4):
            assert left.overlap(BitMask(state, n_bits=2)) == pytest.approx(
                matrix(left)[state, state]
            )
        for right in terms:
            np.testing.assert_allclose(
                expansion_matrix(left.product(right)), matrix(left) @ matrix(right), atol=1e-13
            )


@pytest.mark.parametrize("seed", range(3))
def test_compiled_weyl_matches_dense(seed):
    rng = np.random.default_rng(seed)
    observable = sum(
        complex(*rng.normal(size=2)) * Weyl(int(rng.integers(1, 256)), n_units=2) for _ in range(3)
    )
    rotations = [
        Rotation(Weyl(int(rng.integers(1, 256)), n_units=2), float(rng.normal())) for _ in range(4)
    ]
    expected = expansion_matrix(observable)
    for rotation in reversed(rotations):
        generator = matrix(rotation.generator)
        unitary = expm(-0.25j * rotation.angle * (generator + generator.conj().T))
        expected = unitary.conj().T @ expected @ unitary
    backend = Propagator(basis=Weyl, n_threads=1, pin_threads=False)
    actual = backend.propagate(observable, Circuit(rotations))
    np.testing.assert_allclose(expansion_matrix(actual), expected, atol=3e-12)


def test_custom_symbolic_and_hybrid_readout():
    observable = Weyl(4, n_units=2)
    observable = observable + observable.adjoint()
    circuit = Circuit([Rotation(Weyl(1, n_units=2), Parameter(0))])
    model = SurrogatePropagator(basis=Weyl, n_threads=1).build(observable, circuit)
    numerical = Propagator(basis=Weyl, n_threads=1, pin_threads=False)
    for angle in (0, 0.2, 0.7):
        assert model.evaluate([angle]) == pytest.approx(
            numerical.expectation_value(observable, circuit.bind([angle])).expectation_value
        )
    qtn = pytest.importorskip("quimb.tensor")
    from propaq import hybrid_expectation_value

    rng = np.random.default_rng(17)
    state = rng.normal(size=16) + 1j * rng.normal(size=16)
    state /= np.linalg.norm(state)
    mps = qtn.MatrixProductState.from_dense(state.reshape(4, 4).T.ravel(), dims=[4, 4])
    expected = np.vdot(state, expansion_matrix(observable) @ state).real
    assert hybrid_expectation_value(observable, mps) == pytest.approx(expected)
