"""
Instance-based symbolic builds agree with numerical propagation.
"""

import math

import numpy as np
import pytest
from test_actions import dense_expansion

from propaq import (
    Circuit,
    Dirac,
    FrequencyTruncator,
    Majorana,
    Parameter,
    Pauli,
    Propagator,
    Rotation,
    SurrogatePropagator,
    WeightTruncator,
)
from propaq.compiler import BasisCompileError
from propaq.compiler.passes.rotation import analyze_rotation
from propaq.math import cos, sin


class SizedSign(Pauli):
    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (self.n_units & 1)
        return cos(angle) * self + (sign * sin(angle)) * self.with_bits(self.bits ^ generator.bits)


class Changed(Pauli):
    def conjugate(self, generator, angle):
        return angle * self


class InvalidFrame(Changed):
    clifford_frame = True


def test_capabilities_are_structural_and_reset_on_overrides():
    assert Pauli.clifford_frame and Majorana.clifford_frame
    assert not SizedSign.clifford_frame and not Changed.clifford_frame
    assert analyze_rotation(Pauli.ir()) and analyze_rotation(Majorana.ir())
    assert analyze_rotation(SizedSign.ir()) and analyze_rotation(Dirac.ir()) is None
    with pytest.raises(BasisCompileError, match="clifford_frame requires"):
        InvalidFrame.ir()
    from propaq.compiler.passes.symbolic import validate_symbolic

    validate_symbolic(Dirac.ir())
    validate_symbolic(Changed.ir())


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_symbolic_models_reuse_parameters_fixed_gates_and_files(basis, tmp_path):
    n = 3

    def term(bits):
        return basis(bits, n_units=n)

    observable = term(2) + 0.2 * term(4) + 0.3 * term(11)
    circuit = Circuit(
        [
            [Rotation(term(1), math.pi / 2)],
            [Rotation(term(3), Parameter(0)), Rotation(term(12), -math.pi / 2)],
            [Rotation(term(10), Parameter(2)), Rotation(term(1), Parameter(0))],
        ]
    )
    build = SurrogatePropagator(basis=basis, n_threads=1)
    model = build.build(observable, circuit, initial_state=1)
    assert model.n_params == circuit.n_params == 3
    numerical = Propagator(basis=basis, n_threads=1, pin_threads=False)
    parameters = [[0.21, 0, -0.4], [0, 0, 0.71], [0.4, 0, 1.4]]
    expected = [
        numerical.expectation_value(observable, circuit.bind(p), initial_state=1).expectation_value
        for p in parameters
    ]
    assert model.evaluate_batch(parameters) == pytest.approx(expected, abs=2e-12)
    path = str(tmp_path / "model.gz")
    model.save(path)
    restored = build.module.SurrogateModel.load(path)
    assert restored.evaluate_batch(parameters) == pytest.approx(expected, abs=2e-12)
    complex_model = build.build(1j * observable, circuit, initial_state=1)
    assert complex_model.evaluate_complex_batch(parameters) == pytest.approx(
        [1j * value for value in expected], abs=2e-12
    )
    with pytest.raises(ValueError, match="bind symbolic"):
        numerical.propagate(observable, circuit)


def test_custom_rotation_uses_actual_units_in_symbolic_context():
    prop = SurrogatePropagator(basis=SizedSign, n_threads=1)
    for n in (1, 2, 33, 65):
        observable = SizedSign(1, n_units=n)
        circuit = Circuit([Rotation(SizedSign(3, n_units=n), Parameter(0))])
        model = prop.build(observable, circuit)
        assert model.evaluate([0.3]) == pytest.approx((1 - 2 * (n & 1)) * math.sin(0.3))


def test_symbolic_truncation_and_parameter_validation():
    with pytest.raises(ValueError):
        Parameter(-1)
    with pytest.raises(ValueError):
        Parameter(True)
    term = Pauli(2, n_units=1)
    circuit = Circuit([Rotation(Pauli(1, n_units=1), Parameter(2))])
    with pytest.raises(ValueError, match="every angle slot"):
        circuit.bind([0.3])
    prop = SurrogatePropagator(basis=Pauli, truncation=FrequencyTruncator(0), n_threads=1)
    assert prop.build(term, circuit).evaluate([0, 0, 0.4]) == 0


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("n", [1, 65])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
def test_tableau_opt_in_matches_general_action(basis, n, dtype):
    shift = 2 * (n - 1)
    observable = basis(2 << shift if basis is Pauli else 3 << shift, n_units=n)
    generators = [basis(1 << shift, n_units=n), basis(3 << shift, n_units=n)]
    circuit = Circuit(
        [Rotation(generators[0], 0.37)]
        + [Rotation(generators[i % 2], math.pi / 2) for i in range(120)]
    )
    optimized = Propagator(
        basis=basis, dtype=dtype, clifford_frame=True, n_threads=1, pin_threads=False
    )
    general = Propagator(basis=basis, dtype=dtype, n_threads=1, pin_threads=False)
    actual = optimized.expectation_value(observable, circuit)
    expected = general.expectation_value(observable, circuit)
    assert optimized.clifford_frame
    assert actual.expectation_value == pytest.approx(
        expected.expectation_value, abs=2e-7 if dtype == "float32" else 2e-12
    )
    assert max(actual.n_terms) <= 2


def test_tableau_option_preserves_general_policy_path():
    prop = Propagator(basis=Pauli, clifford_frame=True, truncation=WeightTruncator(1), n_threads=1)
    assert not prop.clifford_frame
    with pytest.raises(ValueError, match="does not declare"):
        Propagator(basis=Changed, clifford_frame=True)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_qiskit_symbolic_wrapper_preserves_affine_bindings(basis):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter as QParameter

    theta = QParameter("theta")
    source = QuantumCircuit(2)
    source.rx(2 * theta + 0.3, 0)
    source.cx(0, 1)
    source.rz(-theta, 1)
    circuit = Circuit.from_qiskit(source, basis=basis, symbolic=True)
    observable = (
        basis(2 if basis is Pauli else 3, n_units=2)
        + 0.3 * basis(4, n_units=2)
        + 0.2 * basis(11, n_units=2)
    )
    prop = SurrogatePropagator(basis=basis, n_threads=1)
    model = prop.build(observable, circuit)
    numerical = Propagator(basis=basis, n_threads=1, pin_threads=False)
    for value in (-0.2, 0, 0.7):
        parameters = circuit.parameter_values({theta: value})
        expected = numerical.expectation_value(
            observable, circuit.bind({theta: value})
        ).expectation_value
        assert model.evaluate(parameters) == pytest.approx(expected, abs=2e-12)
        from qiskit.quantum_info import Statevector

        state = Statevector.from_instruction(source.assign_parameters({theta: value})).data
        exact = np.vdot(state, dense_expansion(observable, 2) @ state).real
        assert model.evaluate(parameters) == pytest.approx(exact, abs=2e-12)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_cirq_symbolic_wrapper_matches_statevector(basis):
    cirq = pytest.importorskip("cirq")
    import sympy

    theta = sympy.Symbol("theta")
    qubits = cirq.LineQubit.range(2)
    source = cirq.Circuit(
        cirq.rx(2 * theta + 0.3)(qubits[0]), cirq.CNOT(*qubits), cirq.rz(-theta)(qubits[1])
    )
    circuit = Circuit.from_cirq(source, basis=basis, symbolic=True)
    observable = (
        basis(2 if basis is Pauli else 3, n_units=2)
        + 0.3 * basis(4, n_units=2)
        + 0.2 * basis(11, n_units=2)
    )
    model = SurrogatePropagator(basis=basis, n_threads=1).build(observable, circuit)
    for value in (-0.2, 0, 0.7):
        state = (
            cirq.Simulator(dtype=np.complex128)
            .simulate(
                cirq.resolve_parameters(source, {theta: value}),
                qubit_order=qubits,
            )
            .final_state_vector.reshape(2, 2)
            .T.ravel()
        )
        expected = np.vdot(state, dense_expansion(observable, 2) @ state).real
        assert model.evaluate(circuit.parameter_values({theta: value})) == pytest.approx(
            expected, abs=2e-12
        )
