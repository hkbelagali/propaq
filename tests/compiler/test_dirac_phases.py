"""Phased Dirac generators match independent matrix exponentials."""

import numpy as np
import pytest
from scipy.linalg import expm
from test_actions import dense, dense_expansion

from propaq import (
    Circuit,
    Dirac,
    Parameter,
    Pauli,
    Propagator,
    Rotation,
    SurrogatePropagator,
)


@pytest.mark.parametrize("phase", [1, -1, -1j, 1j, 0.7 + 0.4j, 0])
def test_eager_dirac_phases_match_unitaries(phase):
    n = 3
    for bits in (9, 15, 18, 36):
        generator = Dirac(bits, n_units=n)
        eta = dense(generator)
        hermitian = (
            phase.real * eta
            if np.allclose(eta, eta.conj().T)
            else phase * eta + complex(phase).conjugate() * eta.conj().T
        )
        unitary = expm(-0.5j * 0.71 * hermitian)
        for key in (1, 3, 9, 15):
            observable = Dirac(key, n_units=n)
            np.testing.assert_allclose(
                dense_expansion(observable.conjugate(generator, 0.71, phase), n),
                unitary.conj().T @ dense(observable) @ unitary,
                atol=2e-12,
            )


def test_compiled_and_symbolic_minus_generators_match_dense():
    n = 3

    def term(bits):
        return Dirac(bits, n_units=n)

    observable = term(3) + 0.2 * term(12)
    circuit = Circuit(
        [
            Rotation(term(9), Parameter(0), generator_phase=-1j),
            Rotation(term(15), 0.4),
            Rotation(term(18), Parameter(1), generator_phase=0.7 + 0.4j),
        ]
    )
    numerical = Propagator(basis=Dirac, n_threads=1, pin_threads=False)
    builder = SurrogatePropagator(basis=Dirac, n_threads=1)
    model = builder.build(observable, circuit, initial_state=3)
    for parameters in ([0, 0], [0.4, -0.7], [1.2, 0.1]):
        bound = circuit.bind(parameters)
        assert bound.layers[0][0].generator_phase == -1j
        reference = dense_expansion(observable, n)
        for layer in reversed(bound.layers):
            for rotation in reversed(layer):
                eta = dense(rotation.generator)
                phase = rotation.generator_phase
                generator = (
                    phase.real * eta
                    if np.allclose(eta, eta.conj().T)
                    else phase * eta + phase.conjugate() * eta.conj().T
                )
                unitary = expm(-0.5j * rotation.angle * generator)
                reference = unitary.conj().T @ reference @ unitary
        expected = reference[3, 3].real
        assert numerical.expectation_value(
            observable, bound, initial_state=3
        ).expectation_value == pytest.approx(expected, abs=2e-12)
        assert model.evaluate(parameters) == pytest.approx(expected, abs=2e-12)


def test_generator_phase_validation():
    with pytest.raises(ValueError, match="finite"):
        Rotation(Pauli(1, n_units=1), 0.3, generator_phase=complex(float("nan")))
    prop = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    with pytest.raises(RuntimeError, match="generator_phase"):
        prop.propagate(
            Pauli(2, n_units=1), Circuit([Rotation(Pauli(1, n_units=1), 0.2, generator_phase=1j)])
        )
