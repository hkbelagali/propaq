"""Local actions, indexed support selection and durable generic progress logs."""

import json
import random

import pytest

from propaq import (
    BitMask,
    Circuit,
    CoefficientTruncator,
    Dirac,
    Expansion,
    Logger,
    Pauli,
    Propagator,
    Rotation,
)
from propaq.compiler.codegen.rust import emit_rust
from propaq.compiler.passes.analysis import unchanged_support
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


class Positioned(Pauli):
    def conjugate(self, generator, angle):
        if not (
            self.bits & (BitMask(1, n_bits=self.n_bits) << generator.bits.trailing_zeros())
        ).any():
            return self
        return 0.2 * self


class DataDependent(Pauli):
    def conjugate(self, generator, angle):
        if not (self.bits & (self.bits | generator.bits)).any():
            return self
        return 0.2 * self


def test_support_masks_can_use_gate_bit_queries_but_not_row_data():
    assert unchanged_support(Positioned.ir()) is not None
    assert unchanged_support(DataDependent.ir()) is None


def test_dirac_local_rules_match_the_original_expansion_with_phases():
    rng = random.Random(19)
    worst = 0.0
    for _ in range(1500):
        n = 6
        p, q = sorted(rng.sample(range(n), 2))
        gp, gq = rng.choice([(1, 2), (2, 1), (3, 3)])
        generator = Dirac((gp << (2 * p)) | (gq << (2 * q)), n_units=n)
        term = Dirac(rng.randrange(1 << (2 * n)), n_units=n)
        phase = rng.choice([1, 0, -1, 1j, -1j, 0.7 + 0.4j])
        angle = rng.uniform(-3, 3)
        expected = Expansion(term._generic_conjugate(generator, angle, phase)).terms
        actual = Expansion(term.conjugate(generator, angle, phase)).terms
        worst = max(
            worst,
            max(
                (
                    abs(expected.get(t, 0) - actual.get(t, 0))
                    for t in expected.keys() | actual.keys()
                ),
                default=0.0,
            ),
        )
    assert worst < 1e-12


def test_support_proof_and_streaming_helpers_are_emitted():
    assert unchanged_support(Supported.ir()) is not None
    assert unchanged_support(Dirac.ir()) is not None
    code = emit_rust(Dirac.ir())
    assert "fn action_support" in code
    assert "basis__two_mode_conjugate_shared" in code
    assert "basis__two_mode_conjugate_emit::<W>" in code


@pytest.mark.parametrize("units", [4, 33, 65, 72])
@pytest.mark.parametrize("threads", [1, 4])
def test_indexed_generic_actions_match_full_post_merge_pruning(units, threads, tmp_path):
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
    visited = 0
    total_rows = 0
    for gate in reversed(gates):
        total_rows += len(expected.terms)
        visited += sum(bool(t.bits.value & gate.generator.bits.value) for t in expected.terms)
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
    assert phases.visited == visited
    assert phases.reclaim_visited < total_rows
    assert phases.inverted_bytes > 0
    if units in (65, 72):
        assert phases.key_words == 3 and phases.position_bytes == 1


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


def test_logger_sampling_and_no_unused_inverted_index(tmp_path):
    path = tmp_path / "sampled.jsonl"
    term = Failing(2, n_units=72)
    prop = Propagator(basis=Failing, logger=Logger(str(path), 2), n_threads=1, pin_threads=False)
    prop.propagate(term, Circuit([Rotation(term, 1)] * 5))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["gate_idx"] for e in events if e["event"] == "gate"] == [0, 2, 4]
    phases = LogParser(str(path)).engine_phases_events[0]
    assert phases.inverted_bytes == 0
    assert phases.key_words == 3 and phases.position_bytes == 1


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
