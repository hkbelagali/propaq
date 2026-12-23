"""
Complex symbolic actions agree with independent dense propagation.
"""

import math

import numpy as np
import pytest
from scipy.linalg import expm
from test_actions import dense, dense_expansion

from propaq import (
    Circuit,
    Dirac,
    Logger,
    Majorana,
    Parameter,
    Pauli,
    Rotation,
    SurrogatePropagator,
    WeightTruncator,
)
from propaq.compiler import BasisCompileError
from propaq.compiler.passes.symbolic import validate_symbolic


class Conditional(Pauli):
    def conjugate(self, generator, angle):
        if angle > 0:
            return self
        return self.with_bits(self.bits ^ generator.bits)


class ThroughHelper(Pauli):
    def positive(self, angle):
        return angle > 0

    def conjugate(self, generator, angle):
        if self.positive(angle):
            return self
        return 0


class LoopConditional(Pauli):
    def conjugate(self, generator, angle):
        value = 0.0
        for index in range(2):
            if value > 0:
                return self
            value = angle
        return self


class Polynomial(Pauli):
    def overlap(self, state):
        return 1j

    def conjugate(self, generator, angle):
        return ((angle / 2) ** 3 + 1j * angle) * self + (1 - angle) * self.with_bits(
            self.bits ^ generator.bits
        )


def test_symbolic_structure_is_checked_before_build():
    for basis in (Conditional, ThroughHelper, LoopConditional):
        with pytest.raises(BasisCompileError, match="control flow"):
            validate_symbolic(basis.ir())
        with pytest.raises(BasisCompileError, match="control flow"):
            basis.compile(surrogate=True)
    for basis in (Pauli, Majorana, Dirac, Polynomial):
        validate_symbolic(basis.ir())


def test_dirac_expansion_surrogate_matches_dense_and_persists(tmp_path):
    n = 3

    def term(bits):
        return Dirac(bits, n_units=n)

    observable = term(3) + 0.2 * term(12) + 0.3j * (term(9) + term(6))
    circuit = Circuit(
        [
            Rotation(term(9), Parameter(0)),
            Rotation(term(15), 0.31),
            Rotation(term(18), Parameter(1)),
            Rotation(term(48), Parameter(0)),
        ]
    )
    builder = SurrogatePropagator(
        basis=Dirac, n_threads=1, logger=Logger(str(tmp_path / "build.jsonl"))
    )
    model = builder.build(observable, circuit, initial_state=3)
    parameters = [[0.1, -0.2], [0, 0], [-0.7, 1.2]]
    expected = []
    for values in parameters:
        operator = dense_expansion(observable, n)
        for rotation in reversed(circuit.bind(values).layers):
            for gate in reversed(rotation):
                generator = dense(gate.generator)
                if not np.allclose(generator, generator.conj().T):
                    generator = generator + generator.conj().T
                unitary = expm(-0.5j * gate.angle * generator)
                operator = unitary.conj().T @ operator @ unitary
        expected.append(operator[3, 3].real)
    assert model.evaluate_batch(parameters) == pytest.approx(expected, abs=2e-12)
    assert model.n_nodes > model.n_params
    path = tmp_path / "general.gz"
    model.save(str(path))
    assert builder.load(path).evaluate_batch(parameters) == pytest.approx(expected, abs=2e-12)
    assert '"event":"gate"' in (tmp_path / "build.jsonl").read_text()
    with pytest.raises(ValueError, match="every angle slot"):
        model.evaluate([0.1])
    with pytest.raises(ValueError, match="finite"):
        model.evaluate([math.nan, 0])


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_builtin_symbolic_actions_match_dense_propagation(basis):
    n = 2
    x, z, y = (basis(bits, n_units=n) for bits in (1, 3, 12))
    circuit = Circuit(
        [Rotation(x, Parameter(0)), Rotation(y, math.pi / 2), Rotation(z, Parameter(0))]
    )
    observable = z + 0.2 * y
    model = SurrogatePropagator(basis=basis, n_threads=1).build(observable, circuit)
    parameters = [[-0.1], [0], [0.4], [1.7]]
    expected = []
    for values in parameters:
        operator = dense_expansion(observable, n)
        for layer in reversed(circuit.bind(values).layers):
            for gate in reversed(layer):
                unitary = expm(-0.5j * gate.angle * dense(gate.generator))
                operator = unitary.conj().T @ operator @ unitary
        expected.append(operator[0, 0].real)
    assert model.evaluate_batch(parameters) == pytest.approx(expected, abs=2e-12)


def test_complex_polynomial_coefficients_and_wide_keys():
    builder = SurrogatePropagator(basis=Polynomial, n_threads=1)
    for n in (1, 33, 65):
        term = Polynomial(2 << (2 * (n - 1)), n_units=n)
        generator = Polynomial(0, n_units=n)
        circuit = Circuit([Rotation(generator, Parameter(0))])
        model = builder.build(1j * term, circuit)
        for angle in (-0.2, 0, 0.7):
            expected = -((angle / 2) ** 3 + 1j * angle + 1 - angle)
            assert model.evaluate_complex([angle]) == pytest.approx(expected)
            if angle == 0:
                assert model.evaluate([angle]) == pytest.approx(expected.real)
            else:
                with pytest.raises(ValueError, match="real value"):
                    model.evaluate([angle])


def test_general_weight_policy_and_complex_readout():
    n = 2
    term = Dirac(3, n_units=n)
    builder = SurrogatePropagator(basis=Dirac, truncation=WeightTruncator(0), n_threads=1)
    circuit = Circuit([Rotation(Dirac(9, n_units=n), Parameter(0))])
    assert builder.build(term, circuit, initial_state=1).evaluate([0.3]) == 0
    complex_model = SurrogatePropagator(basis=Dirac, n_threads=1).build(
        1j * term, Circuit([]), initial_state=1
    )
    assert complex_model.evaluate_complex([]) == 1j
    assert complex_model.evaluate_complex_batch([[], []]) == [1j, 1j]
    with pytest.raises(ValueError, match="real value"):
        complex_model.evaluate([])


@pytest.mark.parametrize("cutoff", [0, 1, 2, 4])
def test_frequency_policy_matches_graded_rotation_formula(cutoff):
    from propaq import FrequencyTruncator, Simplify

    x, y, z = (Pauli(bits, n_units=1) for bits in (1, 3, 2))
    circuit = Circuit(
        [Rotation(x, Parameter(0)), Rotation(y, Parameter(1)), Rotation(x, Parameter(0))]
    )
    policies = [Simplify(), FrequencyTruncator(cutoff)]
    model = SurrogatePropagator(basis=Pauli, truncation=policies, n_threads=1).build(z, circuit)
    values = [[0, 0], [0.3, 0.7], [-0.2, 1.1]]
    expected = [
        (-(math.sin(a) ** 2) if cutoff >= 2 else 0)
        + (math.cos(a) ** 2 * math.cos(b) if cutoff >= 3 else 0)
        for a, b in values
    ]
    assert model.evaluate_batch(values) == pytest.approx(expected, abs=2e-12)
    assert model.n_monomials >= 0


def test_general_model_rejects_invalid_tapes_and_nonfinite_inputs(tmp_path):
    import gzip
    import struct

    builder = SurrogatePropagator(basis=Dirac, n_threads=1)
    term = Dirac(3, n_units=1)
    with pytest.raises(ValueError, match="finite"):
        builder.build(float("inf") * term, Circuit([]))
    path = tmp_path / "bad.gz"
    with gzip.open(path, "wb") as stream:
        stream.write(b"PQGA0001" + struct.pack("<4Q", 1, 1, 1, 0) + struct.pack("<BQQ", 2, 0, 0))
    with pytest.raises(OSError, match="invalid general surrogate"):
        builder.load(path)
    model = builder.build(term, Circuit([]), initial_state=1)
    path.write_bytes(b"not a model")
    with pytest.raises(OSError):
        builder.load(path)
    assert model.evaluate([]) == 1
