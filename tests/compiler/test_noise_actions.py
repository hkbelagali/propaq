"""
Compiled mixing channels agree with independent Kraus evolution.
"""

import json

import numpy as np
import pytest
from scipy.linalg import expm

from propaq import (
    BasisNoise,
    Circuit,
    CoefficientTruncator,
    Expansion,
    Logger,
    Pauli,
    Propagator,
    Rotation,
)
from propaq.compiler import BasisCompileError
from propaq.math import sqrt


class AmplitudeDamping(Pauli):
    coefficient_dtype = "float64"

    def noise(self, strength):
        diagonal = self.z & ~self.x
        result = 0 * self
        for contracted in diagonal.subsets():
            empty = contracted ^ contracted
            erase = empty.interleave(contracted)
            coefficient = (
                sqrt(1 - strength) ** self.x.count()
                * strength ** contracted.count()
                * (1 - strength) ** (diagonal.count() - contracted.count())
            )
            result = result + coefficient * self.with_bits(self.bits ^ erase)
        return result


class Filtered(AmplitudeDamping):
    def keep(self):
        return self.bits.any()


class Imaginary(Pauli):
    def noise(self, strength):
        return 1j * self


def matrix(observable):
    observable = Expansion(observable)
    result = np.zeros((2**observable.n_units,) * 2, dtype=complex)
    for term, coefficient in observable.items():
        local = np.ones((1, 1), dtype=complex)
        for site in reversed(range(term.n_units)):
            local = np.kron(local, term.local_matrix((term.bits.value >> (2 * site)) & 3))
        result += coefficient * local
    return result


def kraus_action(observable, strength, n):
    local = (
        np.diag([1, np.sqrt(1 - strength)]),
        np.array([[0, np.sqrt(strength)], [0, 0]]),
    )
    for site in range(n):
        operators = []
        for kraus in local:
            operator = np.ones((1, 1), dtype=complex)
            for other in reversed(range(n)):
                operator = np.kron(operator, kraus if other == site else np.eye(2))
            operators.append(operator)
        observable = sum(operator.conj().T @ observable @ operator for operator in operators)
    return observable


@pytest.mark.parametrize("strength", [0, 0.27, 1])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
@pytest.mark.parametrize("threads", [1, 4])
def test_all_small_pauli_terms_against_kraus(strength, dtype, threads):
    prop = Propagator(
        basis=AmplitudeDamping,
        noise=BasisNoise(strength),
        dtype=dtype,
        n_threads=threads,
        pin_threads=False,
    )
    for n in (1, 2, 3):
        for bits in range(4**n):
            term = AmplitudeDamping(bits, n_units=n)
            result = prop.propagate(term, Circuit([[]]))
            assert np.allclose(
                matrix(result),
                kraus_action(matrix(term), strength, n),
                atol=2e-6 if dtype == "float32" else 2e-12,
                rtol=0,
            )


def test_layer_order_and_no_python_callbacks(monkeypatch):
    basis, n, strength = AmplitudeDamping, 2, 0.23
    observable = basis(10, n_units=n) + 0.3 * basis(1, n_units=n)
    circuit = Circuit(
        [
            [Rotation(basis(1, n_units=n), 0.4)],
            [Rotation(basis(12, n_units=n), -0.3), Rotation(basis(10, n_units=n), 0.6)],
            [],
        ]
    )
    expected = matrix(observable)
    for layer in reversed(circuit.layers):
        expected = kraus_action(expected, strength, n)
        for rotation in reversed(layer):
            unitary = expm(-0.5j * rotation.angle * matrix(rotation.generator))
            expected = unitary.conj().T @ expected @ unitary
    prop = Propagator(basis=basis, noise=BasisNoise(strength), n_threads=4, pin_threads=False)

    def fail(*args):
        raise AssertionError("the backend must use the compiled noise action")

    monkeypatch.setattr(basis, "noise", fail)
    assert np.allclose(matrix(prop.propagate(observable, circuit)), expected)
    for state in range(2**n):
        result = prop.expectation_value(observable, circuit, initial_state=state)
        assert result.expectation_value == pytest.approx(expected[state, state].real)


def test_noise_destinations_merge_before_the_next_layer(tmp_path):
    basis = AmplitudeDamping
    identity, z = basis(0, n_units=65), basis(2 << 128, n_units=65)
    path, log = tmp_path / "noise.gz", tmp_path / "noise.jsonl"
    prop = Propagator(
        basis=basis, noise=BasisNoise(0.25), n_threads=4, pin_threads=False, logger=Logger(str(log))
    )
    result = prop.propagate(identity + z, Circuit([[]]), filename=str(path))
    assert result.terms == {identity: 1.25, z: 0.75}
    assert basis.load_terms(path).terms == result.terms
    assert dict(basis.stream_terms(path)) == result.terms
    assert any(
        json.loads(line)["event"] == "engine_phases" for line in log.read_text().splitlines()
    )


def test_noise_uses_coefficient_and_compiled_keep_policies():
    prop = Propagator(
        basis=AmplitudeDamping,
        noise=BasisNoise(0.1),
        truncation=CoefficientTruncator(0.2),
        n_threads=1,
        pin_threads=False,
    )
    term = AmplitudeDamping(2, n_units=1)
    assert prop.propagate(term, Circuit([[]])).terms == {term: 0.9}
    prop = Propagator(basis=Filtered, noise=BasisNoise(0.25), n_threads=1, pin_threads=False)
    term = Filtered(2, n_units=1)
    assert prop.propagate(term, Circuit([[]])).terms == {term: 0.75}


def test_noise_respects_real_storage_and_accepts_complex_storage():
    term, circuit = Imaginary(2, n_units=1), Circuit([[]])
    real = Propagator(basis=Imaginary, noise=BasisNoise(0), dtype="float64", n_threads=1)
    with pytest.raises(RuntimeError, match="complex propagation coefficients"):
        real.propagate(term, circuit)
    complex_ = Propagator(basis=Imaginary, noise=BasisNoise(0), dtype="complex128", n_threads=1)
    assert complex_.propagate(term, circuit).terms == {term: 1j}


def test_noise_requires_a_method_and_finite_strength():
    with pytest.raises(ValueError, match="no compiled noise method"):
        Propagator(basis=Pauli, noise=BasisNoise(0.1))
    for strength in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            BasisNoise(strength)


def test_noise_is_opt_in_and_empty_inputs_stay_empty():
    term = AmplitudeDamping(2, n_units=1)
    plain = Propagator(basis=AmplitudeDamping, n_threads=1, pin_threads=False)
    assert plain.propagate(term, Circuit([[]])).terms == {term: 1}
    noisy = Propagator(
        basis=AmplitudeDamping, noise=BasisNoise(0.25), n_threads=1, pin_threads=False
    )
    assert noisy.propagate(term, Circuit([])).terms == {term: 1}
    empty = Expansion({}, basis=AmplitudeDamping, n_units=1)
    assert noisy.propagate(empty, Circuit([[], []])).terms == {}


@pytest.mark.parametrize(
    "settings",
    [
        {"action": float("nan")},
        {"action": float("inf")},
        {"action": 0.2, "damping": 0.1},
    ],
)
def test_raw_noise_settings_are_validated(settings):
    prop = Propagator(basis=AmplitudeDamping, noise=settings, n_threads=1, pin_threads=False)
    with pytest.raises(ValueError):
        prop.propagate(AmplitudeDamping(2, n_units=1), Circuit([[]]))


def test_backend_rejects_a_noise_action_without_a_program():
    prop = Propagator(basis=Pauli, noise={"action": 0.2}, n_threads=1, pin_threads=False)
    with pytest.raises(RuntimeError, match="compiled basis has no noise action"):
        prop.propagate(Pauli(2, n_units=1), Circuit([[]]))


def test_noise_signature_is_checked_before_building():
    class Bad(Pauli):
        def noise(self):
            return self

    with pytest.raises(BasisCompileError, match="wrong signature"):
        Bad.ir()
