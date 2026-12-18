"""Symbolic noise channels share numerical layer and policy semantics."""

import math

import pytest
from test_noise_actions import AmplitudeDamping

from propaq import (
    BasisNoise,
    Circuit,
    CoefficientTruncator,
    Parameter,
    Pauli,
    Propagator,
    Rotation,
    SurrogatePropagator,
    TermBudget,
    UniformNoiseModel,
    WeightTruncator,
)


@pytest.mark.parametrize("noise", [UniformNoiseModel(0.2), 0.2])
def test_uniform_surrogate_noise_matches_numerics(noise):
    x, z = Pauli(1, n_units=1), Pauli(2, n_units=1)
    circuit = Circuit([[], [Rotation(x, Parameter(0))], []])
    builder = SurrogatePropagator(basis=Pauli, noise=noise, n_threads=1)
    model = builder.build(z, circuit)
    assert builder.generic
    for angle in (0, 0.3, 0.7):
        assert model.evaluate([angle]) == pytest.approx(math.exp(-0.6) * math.cos(angle))


def test_mixing_noise_and_empty_layers_match_numeric_outputs(tmp_path):
    n = 2
    observable = AmplitudeDamping(10, n_units=n) + 0.3 * AmplitudeDamping(1, n_units=n)
    circuit = Circuit([[], [Rotation(AmplitudeDamping(3, n_units=n), Parameter(0))], []])
    channel = BasisNoise(0.21)
    symbolic = SurrogatePropagator(basis=AmplitudeDamping, noise=channel, n_threads=1)
    model = symbolic.build(observable, circuit, initial_state=1)
    numeric = Propagator(basis=AmplitudeDamping, noise=channel, n_threads=1, pin_threads=False)
    for angle in (0, 0.4, 1.2):
        expected = numeric.expectation_value(
            observable, circuit.bind([angle]), initial_state=1
        ).expectation_value
        assert model.evaluate([angle]) == pytest.approx(expected, abs=2e-12)
    path = tmp_path / "noisy.gz"
    model.save(str(path))
    assert symbolic.load(path).evaluate([0.4]) == pytest.approx(model.evaluate([0.4]))


def test_noise_only_layers_apply_symbolic_truncation_and_budget():
    z = Pauli(2, n_units=1)
    for floor, expected in ((None, 0), (2, math.exp(-0.2))):
        policy = [WeightTruncator(0), CoefficientTruncator(0.9), TermBudget(floor)]
        symbolic = SurrogatePropagator(basis=Pauli, noise=0.2, truncation=policy, n_threads=1)
        assert symbolic.build(z, Circuit([[]])).evaluate([]) == pytest.approx(expected)
