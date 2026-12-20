"""Checkpoint restart and independent full-sector evolution checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.dirac_paper.model import TwoPerSpeciesDirac, interacting_step, sector_reference
from benchmarks.dirac_paper.sector import SectorTrotter
from benchmarks.dirac_paper.status import read_checkpoint
from benchmarks.dirac_paper.trajectory import TrajectoryConfig, attempt
from benchmarks.engine_rates.replay import key_integer
from propaq import Circuit, CoefficientTruncator, Expansion, Pauli, _rust_core
from propaq.propagators._backend import lower_circuit, to_backend


@pytest.mark.parametrize("interaction", [1.0, 8.0])
def test_sector_update_matches_independent_dense_gates(interaction: float) -> None:
    """Check hopping signs and the combined onsite interaction phase."""
    _, unitary, diagonal, states = sector_reference(2, 2, interaction, 0.1)
    state = np.zeros(len(states), dtype=complex)
    state[states.index(3 | (3 << 4))] = 1
    reference = SectorTrotter.from_lattice(2, 2, interaction, 0.1)
    for _ in range(5):
        state = unitary @ state
        value = reference.advance()
        np.testing.assert_allclose(reference.state.ravel(), state, atol=2e-13, rtol=0)
        assert value == pytest.approx(float(np.vdot(state, diagonal * state).real), abs=2e-13)


@pytest.mark.parametrize("cutoff", [0.0, 1e-3])
def test_midstep_restart_matches_unchunked_propagation(tmp_path: Path, cutoff: float) -> None:
    """A checkpoint boundary must not introduce an extra numerical approximation."""
    config = TrajectoryConfig(
        rows=2, columns=2, interaction=8, cutoff=cutoff, steps=2, workers=1, chunk_gates=6
    )
    calls = 0

    def stop() -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    first = attempt(tmp_path, config, max_seconds=100, stop_requested=stop)
    assert first["status"] == "signal" and first["step"] == 0 and first["gate_offset"] == 6
    completed = attempt(tmp_path, config, resume=True, max_seconds=100)
    assert completed["status"] == "completed" and len(completed["records"]) == 3
    assert len(list(tmp_path.glob("operator-*.bin"))) == 2
    previous = json.loads((tmp_path / "previous.json").read_text())
    assert (tmp_path / previous["operator"]).is_file()
    basis = TwoPerSpeciesDirac
    module = basis.compile()
    program = module.program(8)
    saved = _rust_core.RuntimeTermSum.from_file(
        str(tmp_path / completed["operator"]),
        bits_per_unit=2,
        file_identity=program.file_identity,
        source_hash=program.source_hash,
        kind=program.kind,
    )
    observable = Expansion(
        {basis(3 << (2 * site) | 3 << (2 * (site + 4)), n_units=8): 1.0 for site in range(4)},
        basis=basis,
        n_units=8,
    )
    gates, _ = interacting_step(basis, 2, 2, 8, 0.1)
    full = Circuit([gate for _ in range(2) for layer in gates.layers for gate in layer])
    runner = _rust_core.RuntimePropagator(truncation=CoefficientTruncator(cutoff), n_threads=1)
    runner._set_compiled_basis(module.descriptor(8))
    direct = runner.propagate(
        to_backend(observable, module, dtype="complex128"),
        lower_circuit(full, basis, module, 8),
        filename=None,
    )
    actual = {key_integer(term.words): value for term, value in saved.items()}
    expected = {key_integer(term.words): value for term, value in direct.items()}
    assert actual == pytest.approx(expected, abs=2e-12, rel=2e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
def test_native_output_keeps_dtype_and_wide_file_roundtrip(tmp_path: Path, dtype: str) -> None:
    """Unique output collection preserves values and partial-word serialization."""
    units = 65
    module = Pauli.compile()
    program = module.program(units)
    observable = Expansion(
        {Pauli((3 << 128) | label, n_units=units): 0.25 + label / 13 for label in range(16)},
        basis=Pauli,
        n_units=units,
    )
    original = to_backend(observable, module, dtype=dtype)
    runner = _rust_core.RuntimePropagator(n_threads=1)
    runner._set_compiled_basis(module.descriptor(units))
    output = runner.propagate(
        original, lower_circuit(Circuit([]), Pauli, module, units), filename=None
    )
    path = tmp_path / "operator.bin"
    output.save(str(path))
    loaded = _rust_core.RuntimeTermSum.from_file(
        str(path),
        bits_per_unit=2,
        file_identity=program.file_identity,
        source_hash=program.source_hash,
        kind=program.kind,
    )
    assert output.dtype == original.dtype
    assert {key_integer(term.words): value for term, value in loaded.items()} == {
        key_integer(term.words): value for term, value in original.items()
    }


def test_full_width_initial_checkpoint_can_be_read(tmp_path: Path) -> None:
    """The actual 72-mode checkpoint uses three serialized and four engine words."""
    config = TrajectoryConfig(steps=1, workers=1)
    state = attempt(tmp_path, config, max_seconds=0)
    assert state["status"] == "time_limit" and state["step"] == 0
    resumed = attempt(tmp_path, config, resume=True, max_seconds=0)
    assert resumed["operator"] == state["operator"]


@pytest.mark.parametrize("resume", [False, True])
def test_scalar_only_run_preserves_results_without_operator_writes(
    tmp_path: Path, resume: bool
) -> None:
    """Skip operator writes while retaining scalar results and strict resume checks."""
    config = TrajectoryConfig(
        rows=2, columns=2, interaction=8, cutoff=1e-3, steps=2, workers=1, chunk_gates=6
    )
    expected = attempt(tmp_path / "baseline", config, max_seconds=100)
    root = tmp_path / "scalar"
    original_checkpoint = None
    operators = {}
    old_hash = "0" * 64
    if resume:
        calls = 0

        def stop() -> bool:
            nonlocal calls
            calls += 1
            return calls > 1

        attempt(root, config, max_seconds=100, stop_requested=stop)
        manifest = root / "checkpoint.json"
        state = json.loads(manifest.read_text())
        state["metadata"]["trajectory.py_sha256"] = old_hash
        manifest.write_text(json.dumps(state))
        original_checkpoint = manifest.read_bytes()
        operators = {path.name: path.read_bytes() for path in root.glob("operator-*.bin")}
        with pytest.raises(ValueError, match="checkpoint runner differs"):
            attempt(root, config, resume=True, max_seconds=100, save_operators=False)
    actual = attempt(
        root,
        config,
        resume=resume,
        max_seconds=100,
        save_operators=False,
        resume_runner_sha256=old_hash if resume else None,
    )
    assert actual["status"] == "completed" and "operator" not in actual
    for point, reference in zip(actual["records"], expected["records"], strict=True):
        assert point == pytest.approx(reference, abs=2e-12, rel=2e-12)
    assert read_checkpoint(root) == actual
    assert {path.name: path.read_bytes() for path in root.glob("operator-*.bin")} == operators
    if resume:
        assert (root / "checkpoint.json").read_bytes() == original_checkpoint
    else:
        assert not (root / "checkpoint.json").exists()
        with pytest.raises(FileExistsError, match="no resumable operator"):
            attempt(root, config, resume=True, max_seconds=100, save_operators=False)
