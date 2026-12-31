"""
Check the benchmark problems against dense linear algebra.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from propaq import MajoranaPropagator, PauliPropagator

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(ROOT))

import reference  # noqa: E402
import run_propaq  # noqa: E402
import workloads  # noqa: E402

PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0 + 0j, -1.0]),
}


def product(n, factors):
    """
    Return a dense Pauli product. Qubit 0 is the least significant bit.
    """
    matrix = np.eye(1, dtype=complex)
    for q in range(n):
        matrix = np.kron(PAULI[factors[q]] if q in factors else np.eye(2), matrix)
    return matrix


def dense(problem, label, units):
    """
    Return a generator as a dense Hermitian matrix.
    """
    n = problem.n_units
    if label != "M":
        return product(n, dict(zip(units, label)))
    matrix = np.eye(2**n, dtype=complex)
    for mode in units:
        orbital = mode // 2
        factors = dict.fromkeys(range(orbital), "Z")
        matrix = matrix @ product(n, {**factors, orbital: "XY"[mode % 2]})
    # The Hermitian phase of a monomial is i for two or three modes modulo 4, and 1 otherwise.
    return (1j if len(units) % 4 in (2, 3) else 1) * matrix


def exact(problem):
    """
    Return the expectation value from a dense state vector.
    """
    state = np.zeros(2**problem.n_units, dtype=complex)
    state[problem.state_bits] = 1.0
    matrices = {}
    for label, units, angle in problem.gates:
        key = label, units
        if key not in matrices:
            matrices[key] = dense(problem, label, units)
        state = np.cos(angle / 2) * state - 1j * np.sin(angle / 2) * (matrices[key] @ state)
    value = sum(c * np.vdot(state, dense(problem, g, u) @ state) for g, u, c in problem.observable)
    return value.real


@pytest.mark.parametrize(
    ("problem", "propagator"),
    [
        (workloads.ising(3, nx=3, ny=2), PauliPropagator),
        (workloads.hubbard(3, nx=2, ny=2), MajoranaPropagator),
        (workloads.ucj(1, orbitals=4), MajoranaPropagator),
    ],
    ids=["ising", "hubbard", "ucj"],
)
def test_problem_matches_dense_state(problem, propagator):
    result = propagator(n_threads=1).expectation_value(
        run_propaq.observable(problem),
        run_propaq.circuit(problem),
        initial_state=problem.state_bits,
    )
    assert result.expectation_value == pytest.approx(exact(problem), abs=1e-10)
    assert reference.expectation(problem) == pytest.approx(exact(problem), abs=1e-10)


def test_heavy_hex_lattice():
    edges = workloads.heavy_hex_edges()
    degree = np.bincount(np.array(edges).ravel())
    assert len(set(edges)) == 144
    assert degree.shape == (127,)
    assert np.bincount(degree).tolist() == [0, 2, 89, 36]
