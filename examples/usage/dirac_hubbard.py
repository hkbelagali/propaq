"""Particle-truncated Hubbard propagation against a fixed-sector reference."""

import argparse
from collections.abc import Sequence
from itertools import combinations
from math import comb

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from propaq import Circuit, Dirac, Propagator, Rotation, WeightTruncator


def sector_matrix(key: int, modes: int, states: Sequence[int]) -> NDArray[np.complex128]:
    """Apply canonical fermion operators directly to occupation bitstrings."""
    indices = {state: row for row, state in enumerate(states)}
    matrix = np.zeros((len(states), len(states)), dtype=complex)
    for column, state in enumerate(states):
        sign = 1
        for mode in reversed(range(modes)):
            label = (key >> (2 * mode)) & 3
            for creation in (False, True):
                if not label & (1 if creation else 2):
                    continue
                occupied = bool(state & (1 << mode))
                if occupied == creation:
                    sign = 0
                    break
                sign *= (-1) ** ((state & ((1 << mode) - 1)).bit_count())
                state ^= 1 << mode
            if sign == 0:
                break
        if sign and state in indices:
            matrix[indices[state], column] = sign
    return matrix


def validate(
    *, rows: int = 2, columns: int = 3, steps: int = 2, dt: float = 0.13
) -> tuple[float, int, int, int]:
    """Compare interacting, complex-hopping dynamics in the two-particle sector."""
    if min(rows, columns, steps) < 1:
        raise ValueError("lattice dimensions and steps must be positive")
    sites = rows * columns
    modes = 2 * sites
    if comb(modes, 2) > 256:
        raise ValueError("this dense reference is limited to 256 particle-sector states")
    states = [sum(1 << mode for mode in pair) for pair in combinations(range(modes), 2)]
    rotations = []
    for _ in range(steps):
        for row in range(rows):
            for column in range(columns):
                site = row * columns + column
                neighbors = []
                if column + 1 < columns:
                    neighbors.append((site + 1, np.exp(0.31j)))
                if row + 1 < rows:
                    neighbors.append((site + columns, -1j))
                for neighbor, phase in neighbors:
                    for spin in range(2):
                        left, right = 2 * site + spin, 2 * neighbor + spin
                        key = (1 << (2 * left)) | (2 << (2 * right))
                        rotations.append(
                            Rotation(
                                Dirac(key, n_units=modes),
                                -2 * dt,
                                generator_phase=phase,
                            )
                        )
        for site in range(sites):
            rotations.append(Rotation(Dirac(15 << (4 * site), n_units=modes), 2 * 2.3 * dt))
    state = np.zeros(len(states), dtype=complex)
    state[states.index(3)] = 1
    matrices = {}
    for rotation in rotations:
        key = rotation.generator.bits.value
        if key not in matrices:
            eta = sector_matrix(key, modes, states)
            phase = rotation.generator_phase
            generator = (
                phase.real * eta
                if np.allclose(eta, eta.conj().T)
                else phase * eta + phase.conjugate() * eta.conj().T
            )
            if not isinstance(rotation.angle, float):
                raise ValueError("the numeric reference requires bound angles")
            matrices[key] = expm(-0.5j * rotation.angle * generator)
        state = matrices[key] @ state
    reference = float(np.vdot(state, sector_matrix(15, modes, states) @ state).real)
    backend = Propagator(basis=Dirac, truncation=WeightTruncator(2), n_threads=1, pin_threads=False)
    result = backend.expectation_value(
        Dirac(15, n_units=modes), Circuit(rotations), initial_state=3
    )
    np.testing.assert_allclose(result.expectation_value, reference, atol=2e-11, rtol=0)
    return reference, max(result.n_terms), len(states), len(rotations)


def main() -> None:
    """Validate the lattice selected through command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if min(args.rows, args.columns, args.steps) < 1:
        parser.error("lattice dimensions and steps must be positive")
    value, terms, dimension, gates = validate(**vars(args))
    print(f"Double occupancy: {value:.12f}; reference sector dimension: {dimension}")
    print(f"Rotations: {gates}; maximum retained terms: {terms}")


if __name__ == "__main__":
    main()
