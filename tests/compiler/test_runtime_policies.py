"""
Generic runtime policy updates preserve extrapolator behavior.
"""

import math

import pytest

from propaq import (
    BasisNoise,
    Circuit,
    CoefficientTruncator,
    Pauli,
    Propagator,
    Rotation,
    TermBudget,
    UniformNoiseModel,
    WeightTruncator,
    ZeroNoiseExtrapolator,
)


def test_policy_updates_are_atomic_and_restore_untruncated_results():
    z, x = Pauli(2, n_units=1), Pauli(1, n_units=1)
    circuit = Circuit([Rotation(x, 0.7)])
    prop = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    prop.set_noise(UniformNoiseModel(0.2))
    assert prop.expectation_value(z, circuit).expectation_value == pytest.approx(
        math.exp(-0.2) * math.cos(0.7)
    )
    prop.set_noise(None)
    previous = prop.backend
    with pytest.raises(ValueError, match="no compiled noise"):
        prop.set_noise(BasisNoise(0.1))
    assert prop.backend is previous and prop.noise is None
    prop.set_truncation([WeightTruncator(0)])
    assert prop.expectation_value(z, circuit).expectation_value == 0
    prop.set_truncation(None)
    assert prop.expectation_value(z, circuit).expectation_value == pytest.approx(math.cos(0.7))
    prop.set_truncation({"weight": 2, "coefficient": 0.1, "min_terms": 7})
    assert [type(t).__name__ for t in prop.truncators] == [
        "WeightTruncator",
        "CoefficientTruncator",
        "TermBudget",
    ]
    assert prop.truncators[0].weight == 2
    assert prop.truncators[1].coefficient == 0.1
    assert prop.truncators[2].min_terms == 7


def test_noise_extrapolation_restores_the_original_policy():
    z, x = Pauli(2, n_units=1), Pauli(1, n_units=1)
    original = UniformNoiseModel(0.1)
    prop = Propagator(
        basis=Pauli,
        noise=original,
        truncation=[WeightTruncator(1), CoefficientTruncator(0), TermBudget(None)],
        n_threads=1,
        pin_threads=False,
    )
    model = ZeroNoiseExtrapolator(
        lambda value, a, b: a * value + b, noise_values=[0.001, 0.002, 0.003]
    )
    result = model.run(prop, z, Circuit([Rotation(x, 0.4)]))
    assert abs(result.zero_noise_value - math.cos(0.4)) < 1e-5
    assert prop.noise is original

    def fail_fit(values, a, b):
        raise RuntimeError("fit failed")

    failing = ZeroNoiseExtrapolator(fail_fit, noise_values=[0.001, 0.002, 0.003])
    with pytest.raises(RuntimeError, match="fit failed"):
        failing.run(prop, z, Circuit([Rotation(x, 0.4)]))
    assert prop.noise is original
