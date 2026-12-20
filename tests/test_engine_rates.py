"""Independent correctness checks for engine benchmark workloads."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks.engine_rates.bases import Transfer, Weyl
from benchmarks.engine_rates.reference import dense
from benchmarks.engine_rates.run import circuit, descriptor, observable, rates
from propaq import Dirac, Majorana, Pauli, _rust_core
from propaq.basis import Basis, Expansion
from propaq.propagators._backend import lower_circuit, to_backend, words


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac, Weyl])
def test_benchmark_action_against_dense(basis: type[Basis]) -> None:
    """Compare each local action against a dense matrix exponential."""
    n = 2
    generators = (1, 4, 5, 2) if basis is Weyl else (1, 4, 3, 12)
    for key in generators:
        generator = basis(key, n_units=n)
        matrix = dense(generator)
        if basis is Dirac and not np.allclose(matrix, matrix.conj().T):
            matrix = matrix + matrix.conj().T
        elif basis is Weyl:
            matrix = (matrix + matrix.conj().T) / 2
        unitary = expm(-0.17j * matrix / 2)
        for local in range(16):
            term = basis(local, n_units=n)
            expected = unitary.conj().T @ dense(term) @ unitary
            np.testing.assert_allclose(
                dense(term.conjugate(generator, 0.17)), expected, atol=2e-12, rtol=2e-12
            )


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac, Weyl, Transfer])
@pytest.mark.parametrize("bits", [16, 128, 256])
def test_native_workload_and_profile(basis: type[Basis], bits: int) -> None:
    """Check diagnostics and dispatch against direct Python propagation."""
    obs = observable(basis, 16, bits)
    gates = circuit(basis, bits, 2)
    assert obs.n_units is not None
    expected = obs
    for layer in reversed(gates.layers):
        for gate in reversed(layer):
            assert isinstance(gate.angle, float)
            updated = Expansion(basis=basis, n_units=obs.n_units)
            for term, coefficient in expected.items():
                updated = updated + coefficient * term.conjugate(gate.generator, gate.angle)
            expected = updated
    state = (1 << (obs.n_units * basis.state_bits_per_unit())) - 1
    reference = sum(
        coefficient * term.overlap(type(term.bits)(state, n_bits=term.n_state_bits))
        for term, coefficient in expected.items()
    )
    module = basis.compile()
    terms = to_backend(obs, module, dtype="complex128")
    native_gates = lower_circuit(gates, basis, module, obs.n_units)
    for general in (False, True):
        runner = _rust_core.RuntimePropagator(n_threads=1)
        runner._set_compiled_basis(descriptor(module, obs.n_units, general))
        result = runner.expectation_value(terms, native_gates, initial_state=state, filename=None)
        assert result.expectation_value == pytest.approx(reference.real, rel=1e-10, abs=1e-10)
        assert abs(reference.imag) < 1e-10
        keys = [word for term in obs.terms for word in words(term)]
        seconds, rows, branches = runner._profile_action(
            keys, words(gates.layers[0][0].generator), 0.17, repeats=2
        )
        assert seconds >= 0
        assert rows == 2 * len(obs.terms)
        assert branches >= rows
        if basis is Dirac:
            assert branches <= rows * 16
            _, identity_rows, identity_branches = runner._profile_action(
                keys, words(gates.layers[0][0].generator), 0.0
            )
            assert identity_branches == identity_rows
        for kwargs in ({"repeats": 0}, {"batch_size": 0}, {"batch_size": 65537}):
            with pytest.raises(ValueError, match="invalid action profiling"):
                runner._profile_action(keys, [1], 0.17, **kwargs)
        with pytest.raises(ValueError, match="invalid action profiling"):
            runner._profile_action(keys, [], 0.17)


def test_capacity_rate_definition() -> None:
    """Count logical gate work and worker capacity independently."""
    assert rates(6400, 2, 64)["updates_per_worker_second"] == 50
    with pytest.raises(ValueError):
        rates(1, 0, 64)
