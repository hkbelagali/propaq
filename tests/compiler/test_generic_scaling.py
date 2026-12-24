"""
Native action scaling, LLVM lowering and propagation logs.
"""

import json
import random
from pathlib import Path

import pytest

from propaq import (
    Circuit,
    CoefficientTruncator,
    Dirac,
    Expansion,
    Logger,
    Parameter,
    Pauli,
    Propagator,
    Rotation,
    SurrogatePropagator,
)
from propaq.log_parser import LogParser


class Supported(Pauli):
    def conjugate(self, generator, angle):
        if not (self.bits & generator.bits).any():
            return self
        return 0.5 * self - 0.7 * self.with_bits(self.bits ^ generator.bits) + 0.2 * generator


class Failing(Pauli):
    def conjugate(self, generator, angle):
        if angle < 0:
            return 1j * self
        return self


@pytest.mark.parametrize("pair", [(1, 2), (2, 1), (3, 3)])
@pytest.mark.parametrize("phase", [1, 0, -1, 1j, -1j, 0.7 + 0.4j])
def test_dirac_compiled_action_matches_public_expansion_with_phases(pair, phase):
    rng = random.Random(19)
    units = 6
    p, q = sorted(rng.sample(range(units), 2))
    gp, gq = pair
    generator = Dirac((gp << (2 * p)) | (gq << (2 * q)), n_units=units)
    angle = rng.uniform(-3, 3)
    observable = Expansion(
        {
            Dirac(rng.randrange(1 << (2 * units)), n_units=units): rng.uniform(-1, 1)
            for _ in range(256)
        }
    )
    expected = sum(
        (
            coefficient * term.conjugate(generator, angle, phase)
            for term, coefficient in observable.items()
        ),
        0,
    )
    propagator = Propagator(basis=Dirac, n_threads=1, pin_threads=False)
    actual = propagator.propagate(
        observable, Circuit([Rotation(generator, angle, generator_phase=phase)])
    )
    worst = max(
        (
            abs(expected.terms.get(term, 0) - actual.terms.get(term, 0))
            for term in expected.terms.keys() | actual.terms.keys()
        ),
        default=0.0,
    )
    assert worst < 1e-12


def test_xdsl_verification_and_llvm_lowering_are_available():
    from propaq.compiler.runtime import CompiledModule

    assert Supported.ir().verify() is None
    assert Dirac.ir().verify() is None
    program = CompiledModule(Dirac).program(4)
    assert program.action_address
    assert "define" in program.module_ir


@pytest.mark.parametrize("units", [4, 33, 65, 72])
@pytest.mark.parametrize("threads", [1, 4])
def test_generic_actions_match_post_merge_pruning(units, threads, tmp_path):
    shift = 2 * (units - 1)
    count = 1 << min(2 * units - 2, 10)
    observable = Expansion(
        {
            Supported(i | ((1 << shift) if i % 16 == 0 else 0), n_units=units): 1.0
            for i in range(count)
        }
    )
    gates = [Rotation(Supported(bits, n_units=units), 0.4) for bits in (0, 1 << 2, 3 << shift)]
    expected = observable
    total_rows = 0
    for gate in reversed(gates):
        total_rows += len(expected.terms)
        updated = sum((c * t.conjugate(gate.generator, gate.angle) for t, c in expected.items()), 0)
        expected = Expansion({t: c for t, c in Expansion(updated).items() if abs(c) >= 0.35})
    path = tmp_path / "selection.jsonl"
    prop = Propagator(
        basis=Supported,
        truncation=CoefficientTruncator(0.35),
        logger=Logger(str(path)),
        n_threads=threads,
        pin_threads=False,
    )
    result = prop.propagate(observable, Circuit(gates))
    assert result.terms.keys() == expected.terms.keys()
    for term, coefficient in expected.items():
        assert result.terms[term] == pytest.approx(coefficient, abs=1e-11)
    phases = LogParser(str(path)).engine_phases_events[0]
    assert phases.visited == total_rows


def test_completed_gate_logs_survive_a_later_propagation_failure(tmp_path):
    path = tmp_path / "failure.jsonl"
    term = Failing(2, n_units=1)
    prop = Propagator(
        basis=Failing, dtype="float64", logger=Logger(str(path)), n_threads=1, pin_threads=False
    )
    # Back propagation completes the positive gate before the invalid real-storage action.
    with pytest.raises(RuntimeError, match="complex propagation coefficients"):
        prop.propagate(term, Circuit([Rotation(term, -1), Rotation(term, 1)]))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["gate_idx"] for e in events if e["event"] == "gate"] == [0]
    assert not any(e["event"] == "engine_phases" for e in events)


def test_logger_sampling_records_run_summary(tmp_path):
    path = tmp_path / "sampled.jsonl"
    term = Failing(2, n_units=72)
    prop = Propagator(basis=Failing, logger=Logger(str(path), 2), n_threads=1, pin_threads=False)
    prop.propagate(term, Circuit([Rotation(term, 1)] * 5))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["gate_idx"] for e in events if e["event"] == "gate"] == [0, 2, 4]
    phases = LogParser(str(path)).engine_phases_events[0]
    assert phases.visited == 5


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="requires the Linux full device")
def test_logger_write_failure_reaches_the_caller():
    term = Pauli(2, n_units=1)
    prop = Propagator(
        basis=Pauli,
        logger=Logger("/dev/full"),
        n_threads=1,
        pin_threads=False,
    )
    with pytest.raises(OSError):
        prop.propagate(term, Circuit([Rotation(Pauli(1, n_units=1), 0.2)]))


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="requires the Linux full device")
def test_surrogate_logger_write_failure_reaches_the_caller():
    term = Pauli(2, n_units=1)
    builder = SurrogatePropagator(
        basis=Pauli,
        logger=Logger("/dev/full"),
        n_threads=1,
        pin_threads=False,
    )
    circuit = Circuit([Rotation(Pauli(1, n_units=1), Parameter(0))])
    with pytest.raises(OSError):
        builder.build(term, circuit)


def test_three_word_dispatch_preserves_explicit_clifford_frames():
    import math

    observable = Pauli(2 << 128, n_units=65) + 0.3 * Pauli(1, n_units=65)
    circuit = Circuit(
        [
            Rotation(Pauli(2 | (2 << 128), n_units=65), 0.3),
            Rotation(Pauli(1 << 128, n_units=65), math.pi / 2),
        ]
    )
    expected = observable
    for layer in reversed(circuit.layers):
        for gate in reversed(layer):
            expected = sum(
                (c * t.conjugate(gate.generator, gate.angle) for t, c in expected.items()), 0
            )
    prop = Propagator(basis=Pauli, clifford_frame=True, n_threads=1, pin_threads=False)
    result = prop.propagate(observable, circuit)
    expected = {t: c for t, c in expected.items() if abs(c) > 1e-12}
    actual = {t: c for t, c in result.items() if abs(c) > 1e-12}
    assert actual == pytest.approx(expected, abs=1e-12)
