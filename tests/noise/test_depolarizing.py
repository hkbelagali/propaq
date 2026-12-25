"""
Compiled local depolarization agrees with independent Kraus evolution.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from propaq import (
    Circuit,
    DepolarizingNoise,
    Dirac,
    Expansion,
    Majorana,
    Pauli,
    Propagator,
    Rotation,
)
from propaq.compiler.policy import compile_policy
from tests.basis_examples import Weyl


def matrix(observable: Expansion) -> np.ndarray:
    result = np.zeros((4, 4), dtype=complex)
    local = [np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.array([[0, -1j], [1j, 0]])]
    for term, coefficient in observable.items():
        key = term.bits.value
        result += coefficient * np.kron(local[(key >> 2) & 3], local[key & 3])
    return result


def kraus_action(observable: np.ndarray, probability: float) -> np.ndarray:
    identity = np.eye(2)
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    for site in range(2):
        operators = [np.kron(identity, p) if site == 0 else np.kron(p, identity) for p in paulis]
        observable = (1 - 3 * probability / 4) * observable + probability / 4 * sum(
            operator @ observable @ operator for operator in operators
        )
    return observable


@pytest.mark.parametrize("probability", [0.0, 0.23, 1.0])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
@pytest.mark.parametrize("threads", [1, 4])
def test_all_two_qubit_components_match_kraus(probability: float, dtype: str, threads: int) -> None:
    observable = Expansion({Pauli(key, n_units=2): 1 + key / 17 for key in range(16)})
    actual = Propagator(
        basis=Pauli,
        noise=DepolarizingNoise(probability),
        dtype=dtype,
        n_threads=threads,
        pin_threads=False,
    ).propagate(observable, Circuit([[], []]))
    expected = kraus_action(kraus_action(matrix(observable), probability), probability)
    np.testing.assert_allclose(
        matrix(actual), expected, atol=8e-7 if dtype == "float32" else 2e-13, rtol=0
    )


def test_noncommuting_layers_and_bound_code_do_not_call_python(monkeypatch) -> None:
    observable = Expansion({Pauli(key, n_units=2): 1 + key / 17 for key in [0, 1, 2, 6, 15]})
    layers = [[Rotation(Pauli(5, n_units=2), 0.31)], [], [Rotation(Pauli(3, n_units=2), -0.19)]]
    probability = 0.17
    bound = DepolarizingNoise(probability).compile(Pauli, 2)
    assert bound.depends == 0
    assert "propaq_policy_scalar" in bound.llvm_ir

    def unavailable(self, term):
        raise AssertionError("compiled depolarization must not execute the Python factor")

    monkeypatch.setattr(DepolarizingNoise, "factor", unavailable)
    actual = Propagator(basis=Pauli, noise=bound, n_threads=1, pin_threads=False).propagate(
        observable, Circuit(layers)
    )
    expected = matrix(observable)
    for layer in reversed(layers):
        expected = kraus_action(expected, probability)
        for gate in reversed(layer):
            unitary = expm(-0.5j * gate.angle * matrix(Expansion(gate.generator)))
            expected = unitary.conj().T @ expected @ unitary
    np.testing.assert_allclose(matrix(actual), expected, atol=3e-13)


@pytest.mark.parametrize("probability", [-0.1, 1.1, math.nan, math.inf])
def test_invalid_channel_probabilities_fail(probability: float) -> None:
    with pytest.raises(ValueError, match="probability"):
        DepolarizingNoise(probability)


@pytest.mark.parametrize("basis", [Majorana, Dirac, Weyl])
def test_incompatible_weights_do_not_claim_to_be_qubit_depolarization(basis: type) -> None:
    model = DepolarizingNoise(0.2)
    with pytest.raises(ValueError, match="Pauli basis"):
        model.compile(basis, 2)
    with pytest.raises(ValueError, match="Pauli basis"):
        compile_policy(model, basis, 2)


def test_full_replacement_preserves_identity_on_a_wide_register() -> None:
    bound = DepolarizingNoise(1.0).compile(Pauli, 65)
    assert bound.factor_batch([0, 0, 0, 0, 0, 2], [0, 1]) == [1.0, 0.0]
