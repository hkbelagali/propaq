"""
End-to-end checks for the default compiled propagator.
"""

import gc
import math
import weakref
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from propaq import Circuit, Expansion, Majorana, Pauli, Propagator, Rotation
from propaq.math import cos, sin
from propaq.noise import UniformNoiseModel
from propaq.truncation import CoefficientTruncator

pytest.importorskip("llvmlite")


class GaugePauli(Pauli):
    """
    Pauli keys with a nonlinear sign gauge that preserves binary rotations.
    """

    coefficient_dtype = "float64"
    clifford_frame = False

    def _gauge(self):
        return (self.bits & (self.bits >> 1)).count() % 2

    def _gauge_phase(self, other):
        xor = self.bits ^ other.bits
        xor_x = xor[0::2]
        xor_z = xor[1::2]
        pauli_phase = (
            (self.x & self.z).count()
            + (other.x & other.z).count()
            - (xor_x & xor_z).count()
            + 2 * (self.z & other.x).count()
        )
        xor_gauge = (xor & (xor >> 1)).count() % 2
        return (pauli_phase + 2 * (self._gauge() + other._gauge() - xor_gauge)) % 4

    def product(self, other):
        return (1j ** self._gauge_phase(other)) * self.with_bits(self.bits ^ other.bits)

    def adjoint(self):
        return self

    def overlap(self, state):
        if self.x.any():
            return 0
        return (-1) ** ((self.z & state.bits).count() + self._gauge())

    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (((self._gauge_phase(generator) - 1) >> 1) & 1)
        child = self.with_bits(self.bits ^ generator.bits)
        return cos(angle) * self + (sign * sin(angle)) * child


def _case(basis, n_units=2):
    observable = Expansion({basis(2, n_units=n_units): 1.0})
    circuit = Circuit(
        [
            Rotation(basis(1, n_units=n_units), 0.31),
            Rotation(basis(3, n_units=n_units), -0.27),
            Rotation(basis(2 if n_units == 1 else 6, n_units=n_units), 0.19),
        ]
    )
    return observable, circuit


def _eager_propagate(observable, circuit, *, uniform_noise=None, coefficient_cutoff=None):
    """
    Evaluate basis conjugation directly, independently of the compiled backend.
    """
    terms = dict(observable.terms)
    for layer in reversed(circuit.layers):
        if uniform_noise is not None:
            terms = {
                term: coefficient * math.exp(-uniform_noise * term.weight())
                for term, coefficient in terms.items()
            }
        for rotation in reversed(layer):
            updated = {}
            for term, coefficient in terms.items():
                action = Expansion(term.conjugate(rotation.generator, rotation.angle))
                for child, factor in action.items():
                    updated[child] = updated.get(child, 0j) + coefficient * factor
            terms = {
                term: coefficient
                for term, coefficient in updated.items()
                if coefficient != 0
                and (coefficient_cutoff is None or abs(coefficient) >= coefficient_cutoff)
            }
    return terms


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_default_propagator_matches_eager_basis_actions(basis):
    observable, circuit = _case(basis)
    expected = _eager_propagate(observable, circuit)
    actual = Propagator(basis=basis, n_threads=1, pin_threads=False).propagate(observable, circuit)
    assert actual.terms == pytest.approx(expected, abs=1e-12)


def test_default_pauli_expectation_matches_dense_one_qubit_reference():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    matrices = {1: x, 2: z, 3: y}
    observable = Pauli(2, n_units=1)
    circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.43), Rotation(Pauli(3, n_units=1), -0.28)])
    expected = z.copy()
    for layer in reversed(circuit.layers):
        gate = layer[0]
        unitary = expm(-0.5j * gate.angle * matrices[gate.generator.bits.value])
        expected = unitary.conj().T @ expected @ unitary
    result = Propagator(basis=Pauli, n_threads=1, pin_threads=False).expectation_value(
        observable, circuit
    )
    assert result.expectation_value == pytest.approx(expected[0, 0].real, abs=1e-12)


def test_uniform_noise_matches_eager_weight_damping():
    observable, circuit = _case(Pauli)
    rate = 0.07
    expected = _eager_propagate(observable, circuit, uniform_noise=rate)
    actual = Propagator(
        basis=Pauli,
        noise=UniformNoiseModel(rate),
        n_threads=1,
        pin_threads=False,
    ).propagate(observable, circuit)
    assert actual.terms == pytest.approx(expected, abs=1e-12)


def test_coefficient_truncation_matches_eager_cutoff():
    observable = Expansion(Pauli(1, n_units=1))
    circuit = Circuit([Rotation(Pauli(2, n_units=1), 1e-4)])
    cutoff = 1e-3
    expected = _eager_propagate(observable, circuit, coefficient_cutoff=cutoff)
    actual = Propagator(
        basis=Pauli,
        truncation=CoefficientTruncator(cutoff),
        n_threads=1,
        pin_threads=False,
    ).propagate(observable, circuit)
    assert actual.terms == pytest.approx(expected, abs=1e-12)


def test_invalid_generator_phase_is_rejected_before_program_compilation(monkeypatch):
    import propaq.compiler.runtime as runtime

    def fail_compile(*args, **kwargs):
        pytest.fail("phase validation must precede LLVM program compilation")

    monkeypatch.setattr(runtime, "compile_program", fail_compile)
    propagator = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    observable = Expansion(Pauli(2, n_units=1))
    circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.5, generator_phase=1j)])
    with pytest.raises(ValueError, match="does not accept generator_phase"):
        propagator.propagate(observable, circuit)


@pytest.mark.parametrize("angle", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_angles_are_rejected_before_program_compilation(monkeypatch, angle):
    import propaq.compiler.runtime as runtime

    def fail_compile(*args, **kwargs):
        pytest.fail("angle validation must precede LLVM program compilation")

    monkeypatch.setattr(runtime, "compile_program", fail_compile)
    propagator = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    circuit = Circuit([Rotation(Pauli(1, n_units=1), angle)])
    with pytest.raises(ValueError, match="finite numeric angles"):
        propagator.propagate(Pauli(2, n_units=1), circuit)


def test_default_propagator_matches_eager_cross_word_actions():
    n_units = 65
    observable = Pauli(3 | (1 << 128), n_units=n_units) + 0.25 * Pauli(3 << 128, n_units=n_units)
    circuit = Circuit(
        [
            Rotation(Pauli(1 | (2 << 128), n_units=n_units), 0.6),
            Rotation(Pauli(3 | (3 << 128), n_units=n_units), -0.4),
        ]
    )
    expected = _eager_propagate(observable, circuit)
    actual = Propagator(basis=Pauli, n_threads=1, pin_threads=False).propagate(observable, circuit)
    assert actual.terms == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("n_units", [1, 33])
def test_default_propagator_matches_custom_gauge_eager_actions(n_units):
    high_bit = 1 << (2 * n_units - 1)
    observable = Expansion(GaugePauli(3 | high_bit, n_units=n_units))
    circuit = Circuit(
        [
            Rotation(GaugePauli(1, n_units=n_units), 0.41),
            Rotation(GaugePauli(2, n_units=n_units), -0.22),
        ]
    )
    expected = _eager_propagate(observable, circuit)
    actual = Propagator(basis=GaugePauli, n_threads=1, pin_threads=False).propagate(
        observable, circuit
    )
    assert actual.terms == pytest.approx(expected, abs=1e-12)


def test_native_descriptor_retains_program_after_python_caches_clear():
    propagator = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    observable, circuit = _case(Pauli, n_units=1)
    propagator.propagate(observable, circuit)
    module = propagator.module
    program = module.program(1)
    reference = weakref.ref(program)
    module._programs.clear()
    module._descriptors.clear()
    del program
    gc.collect()
    assert reference() is not None


@pytest.mark.parametrize("basis", [Pauli, Majorana, GaugePauli])
def test_forced_general_action_path_matches_eager_and_restores_cache(basis):
    propagator = Propagator(basis=basis, n_threads=1, pin_threads=False)
    observable, circuit = _case(basis, n_units=1)
    expected = _eager_propagate(observable, circuit)
    module = propagator.module
    original = module.program(1)
    previous_descriptor = module._descriptors.get(1)
    module._programs[1] = replace(original, fixed_action=None)
    module._descriptors.pop(1, None)
    try:
        actual = propagator.propagate(observable, circuit)
    finally:
        module._programs[1] = original
        if previous_descriptor is None:
            module._descriptors.pop(1, None)
        else:
            module._descriptors[1] = previous_descriptor
    assert actual.terms == pytest.approx(expected, abs=1e-12)
