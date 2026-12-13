"""Hubbard gates and independent references for arXiv 2611.32902."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from examples.usage.dirac_hubbard import sector_matrix
from propaq import Circuit, Dirac, Rotation


class TwoPerSpeciesDirac(Dirac):
    """Keep at most two annihilation operators in each spin block."""

    def keep(self) -> bool:
        """Apply the exact species cutoff for the two-doublon experiment."""
        annihilation = self.bits[1::2]
        split = self.n_units // 2
        return annihilation[:split].count() <= 2 and annihilation[split:].count() <= 2


def edges(rows: int, columns: int) -> tuple[tuple[int, int], ...]:
    """Return sorted unique undirected nearest-neighbor edges on the torus."""
    if min(rows, columns) < 2:
        raise ValueError("the periodic lattice needs at least two rows and columns")
    result = set()
    for row in range(rows):
        for column in range(columns):
            site = row * columns + column
            for neighbor in (
                row * columns + (column + 1) % columns,
                ((row + 1) % rows) * columns + column,
            ):
                result.add((min(site, neighbor), max(site, neighbor)))
    return tuple(sorted(result))


def hopping_key(left: int, right: int) -> int:
    """Encode creation at the lower mode and annihilation at the upper mode."""
    left, right = sorted((left, right))
    return (1 << (2 * left)) | (2 << (2 * right))


def free_step(rows: int, columns: int, dt: float, *, inverse: bool = False) -> Circuit:
    """Build a second-order hopping step with propaq's half-angle convention."""
    sites = rows * columns
    half = [Rotation(Dirac(hopping_key(i, j), n_units=sites), -dt) for i, j in edges(rows, columns)]
    gates = half + half[::-1]
    if inverse:
        reversed_gates = []
        for gate in gates[::-1]:
            if not isinstance(gate.angle, float):
                raise ValueError("the numeric reference requires bound angles")
            reversed_gates.append(Rotation(gate.generator, -gate.angle))
        gates = reversed_gates
    return Circuit(gates)


def free_matrix(rows: int, columns: int, dt: float) -> NDArray[np.complex128]:
    """Compose independent two-site single-particle matrix exponentials."""
    sites = rows * columns
    result = np.eye(sites, dtype=complex)
    links = edges(rows, columns)
    for left, right in (*links, *links[::-1]):
        a, b = result[left].copy(), result[right].copy()
        cosine, sine = np.cos(dt / 2), 1j * np.sin(dt / 2)
        result[left], result[right] = cosine * a + sine * b, sine * a + cosine * b
    return result


def free_hamiltonian(rows: int, columns: int) -> NDArray[np.float64]:
    """Build the nearest-neighbor single-particle hopping matrix with t equal to one."""
    result = np.zeros((rows * columns,) * 2)
    for left, right in edges(rows, columns):
        result[left, right] = result[right, left] = -1
    return result


def spin_states(sites: int, particles: int) -> list[int]:
    """Order the fixed-spin Fock sector with all up modes before down modes."""
    occupations = [
        sum(1 << site for site in occupied) for occupied in combinations(range(sites), particles)
    ]
    return [up | (down << sites) for up in occupations for down in occupations]


def interacting_step(
    basis: type[Dirac],
    rows: int,
    columns: int,
    interaction: float,
    dt: float,
) -> tuple[Circuit, list[tuple[int, float]]]:
    """Return the palindromic step and physical Hamiltonian coefficients."""
    sites = rows * columns
    terms = [
        (hopping_key(i + spin * sites, j + spin * sites), -1.0)
        for i, j in edges(rows, columns)
        for spin in (0, 1)
    ]
    terms += [(3 << (2 * site) | 3 << (2 * (site + sites)), interaction) for site in range(sites)]
    half = [Rotation(basis(key, n_units=2 * sites), coefficient * dt) for key, coefficient in terms]
    return Circuit(half + half[::-1]), terms


def sector_reference(
    rows: int,
    columns: int,
    interaction: float,
    dt: float,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.float64], list[int]]:
    """Build exact and Trotter references in the fixed two-particle spin sectors."""
    sites = rows * columns
    if sites > 4:
        raise ValueError("the interacting dense control is limited to four sites")
    states = spin_states(sites, 2)
    step, terms = interacting_step(Dirac, rows, columns, interaction, dt)
    matrices = {}
    hamiltonian = np.zeros((len(states),) * 2, dtype=complex)
    for key, coefficient in terms:
        eta = sector_matrix(key, 2 * sites, states)
        generator = eta if np.array_equal(eta, eta.conj().T) else eta + eta.conj().T
        matrices[key] = generator
        hamiltonian += coefficient * generator
    unitary = np.eye(len(states), dtype=complex)
    for layer in step.layers:
        for gate in layer:
            if not isinstance(gate.angle, float):
                raise ValueError("the numeric reference requires bound angles")
            unitary = expm(-0.5j * gate.angle * matrices[gate.generator.bits.value]) @ unitary
    mask = (1 << sites) - 1
    doublons = np.array(
        [((state & mask) & (state >> sites)).bit_count() for state in states], dtype=float
    )
    return hamiltonian, unitary, doublons, states
