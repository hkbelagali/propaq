"""Check captured replay independently of benchmark timing claims."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.engine_rates.bases import Weyl
from benchmarks.engine_rates.matched import capture_table, run_case, validate_fixed, validate_replay
from benchmarks.engine_rates.replay import ReplayTable, compile_replay, key_integer
from benchmarks.engine_rates.run import circuit, descriptor, observable
from propaq import Dirac, Majorana, Pauli, _rust_core
from propaq.basis import Basis
from propaq.propagators._backend import lower_circuit, to_backend, words


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac, Weyl])
@pytest.mark.parametrize("bits", [64, 256])
def test_replay_preserves_every_final_coefficient(basis: type[Basis], bits: int) -> None:
    """Compare full propagated expansions rather than only one expectation."""
    obs = observable(basis, 32, bits)
    assert obs.n_units is not None
    gates = circuit(basis, bits, 8)
    module = basis.compile()
    runner = _rust_core.RuntimePropagator(n_threads=1)
    runner._set_compiled_basis(descriptor(module, obs.n_units, True))
    keys = [words(term) for term in obs.terms]
    table = capture_table(runner, keys, gates)
    replay = compile_replay(table)
    native_terms = to_backend(obs, module, dtype="complex128")
    native_gates = lower_circuit(gates, basis, module, obs.n_units)
    real = runner.propagate(native_terms, native_gates, filename=None)
    expected = {key_integer(term.words): factor for term, factor in real.items()}
    runner._set_compiled_basis(descriptor(module, obs.n_units, False))
    automatic = runner.propagate(native_terms, native_gates, filename=None)
    automatic_terms = {key_integer(term.words): factor for term, factor in automatic.items()}
    assert automatic_terms == pytest.approx(expected, rel=1e-12, abs=1e-12)
    validate_fixed(keys, replay, module.program(obs.n_units))
    for mode in ("arena", "fixed"):
        spec = replay.descriptor(module.program(obs.n_units), mode, False)
        validate_replay(runner, keys, table, spec)
        runner._set_compiled_basis(spec)
        result = runner.propagate(native_terms, native_gates, filename=None)
        actual = {key_integer(term.words): factor for term, factor in result.items()}
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert table.validated_rows == len(keys) * 4
    assert len(table.digest) == 64


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac, Weyl])
def test_replay_preserves_physical_work(basis: type[Basis], tmp_path: Path) -> None:
    """Require identical visits, contributions and merge hits on every path."""
    records = run_case(basis, count=512, bits=64, workers=2, repeats=1, reverse=True, logs=tmp_path)
    assert len(records) == (6 if basis in (Pauli, Majorana) else 3)
    for row in records:
        assert row["captured_rows"] == 2048
        assert row["logical_updates"] == 4096
        assert row["phases"]["declined"] == 0
        assert row["phases"]["exchange_hits"] == row["phases"]["emitted"]


def test_capture_rejects_invalid_inputs() -> None:
    """Fail clearly for missing owners, wrong widths and nonfinite angles."""
    runner = _rust_core.RuntimePropagator(n_threads=1)
    with pytest.raises(ValueError, match="installed"):
        runner._capture_action([], [1], 0.17)
    module = Pauli.compile()
    runner._set_compiled_basis(module.descriptor(64))
    for keys, generator, angle in (
        ([1], [1, 0], 0.17),
        ([1, 0], [], 0.17),
        ([], [1, 0], float("nan")),
    ):
        with pytest.raises(ValueError, match="invalid action capture"):
            runner._capture_action(keys, generator, angle)
    assert runner._capture_action([], [1, 0], 0.17) == []


def test_table_rejects_unmatched_work() -> None:
    """The selector is a checked finite-domain compression, not an assumption."""
    with pytest.raises(ValueError, match="closed spectator"):
        ReplayTable.from_captures([[0]], (1,), (0.17,), [[(0, [16], 1j)]])
    with pytest.raises(ValueError, match="selector"):
        ReplayTable.from_captures(
            [[0], [0x30], [0x50]], (1,), (0.17,), [[(0, [0], 1j), (1, [0x30], 1j), (2, [0x50], 2j)]]
        )
    with pytest.raises(ValueError, match="row order"):
        ReplayTable.from_captures([[0], [1]], (1,), (0.17,), [[(1, [1], 1j), (0, [0], 1j)]])
    with pytest.raises(ValueError, match="duplicate destinations"):
        ReplayTable.from_captures([[0]], (1,), (0.17,), [[(0, [0], 1j), (0, [0], 1j)]])
