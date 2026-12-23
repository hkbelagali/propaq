"""The scalar LLVM rotation path preserves the checked batch action semantics."""

import ctypes
import math
import random

import pytest

from propaq import Circuit, CoefficientTruncator, Expansion, Majorana, Pauli, Propagator, Rotation
from propaq.math import cos, sin


class ReversePauli(Pauli):
    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        sign = 1 - 2 * (((self._phase_exponent(generator) + 1) >> 1) & 1)
        return cos(angle) * self + (sign * sin(angle)) * self.with_bits(self.bits ^ generator.bits)


@pytest.mark.parametrize("basis", [Pauli, Majorana, ReversePauli])
@pytest.mark.parametrize("units", [2, 65])
def test_rotation_sign_matches_python_algebra(basis, units):
    program = basis.compile().program(units)
    assert program.rotation_sign_address
    words = program.word_count
    signature = ctypes.CFUNCTYPE(
        ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)
    )
    action = signature(program.rotation_sign_address)
    array = ctypes.c_uint64 * words
    rng = random.Random(209)
    for _ in range(200):
        key, gen = (rng.getrandbits(2 * units) for _ in range(2))
        term, generator = basis(key, n_units=units), basis(gen, n_units=units)
        actual = action(
            array(*(key >> (64 * i) & ((1 << 64) - 1) for i in range(words))),
            array(*(gen >> (64 * i) & ((1 << 64) - 1) for i in range(words))),
        )
        child = basis(key ^ gen, n_units=units)
        expected = Expansion(term.conjugate(generator, 0.37)).terms.get(child, 0) / math.sin(0.37)
        # An identity generator has no distinct sine child.
        if gen == 0:
            expected = 0
        assert actual == pytest.approx(expected)


@pytest.mark.parametrize("basis", [Pauli, Majorana, ReversePauli])
@pytest.mark.parametrize("units", [2, 65])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
def test_direct_and_batch_rotations_match_with_claims_and_overflow(basis, units, dtype):
    rng = random.Random(443)
    active = min(10, 2 * units)
    background = ((1 << (2 * units)) - 1) ^ ((1 << active) - 1)
    observable = Expansion(
        {
            basis(background | key, n_units=units): rng.uniform(-0.4, 0.4)
            * (1 + 0.3j if dtype == "complex128" else 1)
            for key in range(1 << active)
        }
    )
    circuit = Circuit(
        [
            Rotation(basis(rng.randrange(1, 1 << active), n_units=units), angle)
            for angle in [0.01, 0.7, -0.3, math.pi, math.pi / 2, 0.2]
        ]
    )
    options = dict(
        basis=basis,
        dtype=dtype,
        truncation=CoefficientTruncator(0.03),
        n_threads=4,
        pin_threads=False,
    )
    direct = Propagator(**options).propagate(observable, circuit)
    batch = Propagator(**options, batch_size=17).propagate(observable, circuit)
    assert direct.terms.keys() == batch.terms.keys()
    for key, value in direct.items():
        assert value == pytest.approx(batch.terms[key], abs=2e-6 if dtype == "float32" else 1e-12)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_direct_rotation_avoids_the_noop_reclaim_collective(basis, monkeypatch, capfd):
    import json

    # The debug events and the reclaim step exist only in the previous engine.
    monkeypatch.setenv("PROPAQ_ENGINE", "current")
    monkeypatch.setenv("PROPAQ_ENGINE_DEBUG", "1")
    observable = basis(2, n_units=1) + 0.2 * basis(3, n_units=1)
    # Accumulate enough no-op gates that the batch reclaim timer is visible
    # at the debug log's microsecond precision, even on a fast idle worker.
    circuit = Circuit(
        [Rotation(basis(1, n_units=1), 0.0) for _ in range(100)]
        + [Rotation(basis(1, n_units=1), 0.2)]
    )
    options = dict(
        basis=basis, truncation=CoefficientTruncator(0.1), n_threads=4, pin_threads=False
    )
    direct = Propagator(**options).expectation_value(observable, circuit)
    direct_events = [
        json.loads(line)["propaq_engine_debug"]
        for line in capfd.readouterr().err.splitlines()
        if '"propaq_engine_debug"' in line
    ]
    batch = Propagator(**options, batch_size=17).expectation_value(observable, circuit)
    batch_events = [
        json.loads(line)["propaq_engine_debug"]
        for line in capfd.readouterr().err.splitlines()
        if '"propaq_engine_debug"' in line
    ]
    assert direct.expectation_value == pytest.approx(batch.expectation_value)
    assert direct.n_terms == batch.n_terms
    assert direct_events[-1]["claimed_rows"] == batch_events[-1]["claimed_rows"] == 1
    assert direct_events[-1]["folded_partition_gates"] > 0
    assert direct_events[-1]["unfolded_partition_gates"] == 0
    assert batch_events[-1]["unfolded_partition_gates"] > 0
    assert direct_events[-1]["reclaim_action_s"] == 0
    assert batch_events[-1]["reclaim_action_s"] > 0
