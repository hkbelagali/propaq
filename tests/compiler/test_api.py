"""
Layout, compiler diagnostics, and backend feature integration.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects.builtin import ModuleOp

from propaq import (
    Basis,
    BitMask,
    Circuit,
    Dirac,
    Expansion,
    Logger,
    Majorana,
    Pauli,
    Propagator,
    Rotation,
)
from propaq.compiler import BasisCompileError
from propaq.compiler.dialects import EXPANSION, functions, stable_digest


class Imaginary(Basis):
    @property
    def n_bits(self):
        return self.n_units

    def product(self, other):
        return ((-1) ** (self.bits & other.bits).count()) * self.with_bits(self.bits ^ other.bits)

    def adjoint(self):
        return ((-1) ** self.bits.count()) * self

    def weight(self):
        return 2 * self.bits.count()

    def overlap(self, state):
        return (1j ** self.bits.count()) * ((-1) ** (self.bits & state.bits).count())

    def conjugate(self, generator, angle):
        if self.bits == generator.bits:
            return self
        factor = (-1 % -2) // -1
        return factor * self


class InvalidCondition(Pauli):
    def weight(self):
        if self.bits:
            return 1
        return 0


class InvalidNarrowing(Pauli):
    def weight(self):
        return 1j


class Projected(Pauli):
    def keep(self):
        return self.weight() <= 1

    def noise_key(self):
        return self.weight()


def test_sized_masks_and_keyword_only_units():
    term = Pauli(BitMask("00000010"))
    assert term.n_units == 4 and term.n_bits == 8
    assert term == Pauli(2, n_units=4)
    assert Pauli(BitMask("00000000")).n_units == 4
    with pytest.raises(ValueError, match="keyword-only"):
        Pauli(2)
    with pytest.raises(TypeError):
        Pauli(2, 4)
    with pytest.raises(ValueError, match="disagrees"):
        Pauli(BitMask("0010"), n_units=4)
    with pytest.raises(ValueError, match="fit"):
        Pauli(16, n_units=2)
    with pytest.raises(AttributeError, match="immutable"):
        term.bits = BitMask("00")


def test_bitmasks_across_machine_words():
    bits = BitMask((1 << 129) | (1 << 63) | 1, n_bits=130)
    assert bits[0::2].n_bits == 65
    assert bits[0::2].interleave(bits[1::2]) == bits
    assert (bits << 64).value == (1 << 127) | (1 << 64)
    assert (bits >> 64).value == 1 << 65
    prefix = bits.prefix_parity()
    for i in range(bits.n_bits):
        assert prefix[i] == ((bits.value & ((1 << i) - 1)).bit_count() % 2)
    assert len(list(BitMask(5, n_bits=4).subsets())) == 4
    assert (BitMask(0, n_bits=2) | 8).value == 0


def test_ir_does_not_build_and_has_typed_control_flow(monkeypatch):
    import propaq.compiler.build as build

    monkeypatch.setattr(build, "build", lambda *a, **k: pytest.fail("IR access built Rust"))
    ir = Dirac.ir()
    assert isinstance(ir, ModuleOp)
    ir.verify()
    assert stable_digest(ir) == stable_digest(Dirac.ir())
    assert any(op.name == "propaq.loop" for op in ir.walk())
    assert any(EXPANSION in fn.function_type.outputs for fn in functions(ir))


@pytest.mark.parametrize(
    "basis, message",
    [(InvalidCondition, "conditions must be boolean"), (InvalidNarrowing, "complex component")],
)
def test_compiler_errors_name_the_method_and_line(basis, message):
    with pytest.raises(BasisCompileError, match=rf"{basis.__name__}.weight:\d+:.*{message}"):
        basis.ir()


@pytest.mark.parametrize("n_units", [1, 64, 65])
def test_complex_overlaps_use_both_coefficient_components(n_units):
    prop = Propagator(basis=Imaginary, n_threads=1, pin_threads=False)
    key = 1 << (n_units - 1)
    observable = -1j * Imaginary(key, n_units=n_units)
    assert prop.expectation_value(observable, Circuit([])).expectation_value == pytest.approx(1)
    assert prop.expectation_value(
        observable, Circuit([]), initial_state=key
    ).expectation_value == pytest.approx(-1)
    with pytest.raises(ValueError, match="real expectation"):
        prop.expectation_value(Imaginary(key, n_units=n_units), Circuit([]))


def test_loaded_module_is_reused_without_rebuilding(monkeypatch):
    import propaq.compiler.build as build

    module = Pauli.compile()
    monkeypatch.setattr(
        build, "build_settings", lambda: pytest.fail("loaded module requested a rebuild")
    )
    assert Pauli.compile() is module


def test_noise_respects_weights_above_the_number_of_units():
    observable = -1j * Imaginary(1, n_units=1)
    circuit = Circuit([Rotation(Imaginary(0, n_units=1), 0.0)])
    prop = Propagator(basis=Imaginary, noise=0.13, n_threads=1, pin_threads=False)
    assert prop.expectation_value(observable, circuit).expectation_value == pytest.approx(
        np.exp(-0.26)
    )

    class Noise:
        def damping_factor(self, weight, layer):
            return np.exp(-0.13 * weight)

    custom = Propagator(basis=Imaginary, noise=Noise(), n_threads=1, pin_threads=False)
    assert custom.expectation_value(observable, circuit).expectation_value == pytest.approx(
        np.exp(-0.26)
    )


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac])
def test_noise_logging_persistence_and_streaming(tmp_path, basis):
    from propaq import CoefficientTruncator, UniformNoiseModel

    term = basis(2 if basis is Pauli else 3, n_units=1)
    generator = basis(1, n_units=1)
    circuit = Circuit([Rotation(generator, 0.7)])
    log = tmp_path / "run.jsonl"
    filename = tmp_path / "terms.gz"
    prop = Propagator(
        basis=basis,
        noise=UniformNoiseModel(0.13),
        truncation=CoefficientTruncator(1e-12),
        logger=Logger(str(log)),
        n_threads=1,
        pin_threads=False,
    )
    result = prop.expectation_value(term, circuit, filename=str(filename))
    expected = sum(
        coefficient * np.exp(-0.13 * term.weight()) * child.overlap(BitMask(0, n_bits=1))
        for child, coefficient in Expansion(term.conjugate(generator, 0.7)).items()
    )
    assert result.expectation_value == pytest.approx(expected.real)
    loaded = basis.load_terms(filename)
    streamed = Expansion(dict(basis.stream_terms(filename)))
    assert loaded.terms == streamed.terms
    assert loaded.terms == prop.propagate(term, circuit).terms
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert any(e["event"] == "gate" and e["terms"] == len(loaded) for e in events)


def test_zero_expansion_retains_size(tmp_path):
    zero = 0 * Pauli(0, n_units=3)
    prop = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    result = prop.propagate(zero, Circuit([Rotation(Pauli(1, n_units=3), 0.4)]))
    assert len(result) == 0 and result.n_units == 3
    path = tmp_path / "zero.gz"
    zero.save(path)
    loaded = Pauli.load_terms(path)
    assert len(loaded) == 0 and loaded.n_units == 3


def test_compiled_keep_and_noise_programs():
    prop = Propagator(
        basis=Projected,
        noise={"key_factors": {1: 0.5}, "default": 1.0},
        n_threads=1,
        pin_threads=False,
    )
    observable = Projected(2, n_units=2) + Projected(10, n_units=2)
    circuit = Circuit([Rotation(Projected(0, n_units=2), 0.0)])
    result = prop.propagate(observable, circuit)
    assert result.terms == {Projected(2, n_units=2): 0.5}


def test_memory_guard_stops_oversized_process():
    guard = Path(__file__).resolve().parents[2] / "scripts" / "memory_guard.py"
    result = subprocess.run(
        [
            sys.executable,
            str(guard),
            "--limit-mib",
            "64",
            "--",
            sys.executable,
            "-c",
            "import time; x = bytearray(160 * 1024**2); time.sleep(2)",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 137
    assert "terminating process group" in result.stdout


def test_qiskit_adapter_uses_public_basis_api():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    qc = QuantumCircuit(2)
    qc.rx(0.3, 0)
    qc.cx(0, 1)
    qc.rz(0.7, 1)
    circuit = Circuit.from_qiskit(qc, basis=Pauli)
    prop = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    matrix = np.diag([1, -1, 1, -1])
    u = Operator(qc).data
    expected = (u.conj().T @ matrix @ u)[0, 0].real
    assert prop.expectation_value(Pauli(2, n_units=2), circuit).expectation_value == pytest.approx(
        expected
    )


@pytest.mark.parametrize("basis_name", ["Pauli", "Majorana"])
def test_cirq_adapter_constructs_public_rotations(basis_name):
    cirq = pytest.importorskip("cirq")
    import propaq

    basis = getattr(propaq, basis_name)
    a, b = cirq.LineQubit.range(2)
    circuit = Circuit.from_cirq(cirq.Circuit(cirq.rz(0.25)(a), cirq.rz(0.5)(b)), basis=basis)
    rotations = [rotation for layer in circuit.layers for rotation in layer]
    assert len(rotations) == 2
    assert all(type(r.generator) is basis and r.generator.n_units == 2 for r in rotations)


@pytest.mark.parametrize("key_aware", [False, True])
def test_noise_callback_preserves_python_exceptions(key_aware):
    class Noise:
        def damping_factor(self, *_):
            raise LookupError("noise callback failed")

    noise = Noise()
    if key_aware:
        noise.damping_factor_term = noise.damping_factor
    term = Pauli(1, n_units=1)
    circuit = Circuit([Rotation(term, 0.2)])
    propagator = Propagator(basis=Pauli, noise=noise, n_threads=1, pin_threads=False)
    with pytest.raises(LookupError, match="noise callback failed"):
        propagator.expectation_value(term, circuit)
