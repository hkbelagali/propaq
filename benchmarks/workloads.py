"""
Define the circuits that every benchmark uses.

A `Problem` does not depend on a package or on a version of propaq. Each runner
converts it to the objects of its own package. All rotations use the half-angle
convention. A gate with the generator `P` and the angle `theta` is `exp(-i * theta * P / 2)`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Problem:
    """
    A circuit, an observable, and a computational reference state.

    A Pauli generator is a pair of a label and its qubits, such as `("ZZ", (0, 1))`. A
    Majorana generator is a pair of the label `"M"` and its sorted mode indices. Modes `2k`
    and `2k + 1` belong to orbital `k`.

    Attributes:
        basis: The operator basis, `"pauli"` or `"majorana"`.
        n_units: The number of qubits or orbitals.
        gates: The generators and angles, in the order in which they act on the state.
        observable: The generators and coefficients of the observable.
        state: The occupied qubits or orbitals of the reference state.
        params: The parameters that identify the problem.
    """

    basis: str
    n_units: int
    gates: list[tuple[str, tuple[int, ...], float]]
    observable: list[tuple[str, tuple[int, ...], float]]
    state: tuple[int, ...] = ()
    params: dict[str, float | int | str] = field(default_factory=dict)

    @property
    def state_bits(self) -> int:
        """
        The reference state as an integer with one bit for each unit.
        """
        return sum(1 << unit for unit in self.state)


def grid_edges(nx: int, ny: int) -> list[tuple[int, int]]:
    """
    Return the nearest-neighbor pairs of an open grid in row-major order.
    """
    edges = []
    for y in range(ny):
        for x in range(nx):
            site = y * nx + x
            if x + 1 < nx:
                edges.append((site, site + 1))
            if y + 1 < ny:
                edges.append((site, site + nx))
    return edges


def heavy_hex_edges() -> list[tuple[int, int]]:
    """
    Return the 144 couplings of the 127-qubit heavy-hexagonal lattice.

    Seven long rows alternate with six rows of four connecting qubits. The first row has no
    last site and the last row has no first site.
    """
    index: dict[tuple[int, int], int] = {}
    for row in range(13):
        if row % 2:
            columns = range(0 if row % 4 == 1 else 2, 15, 4)
        else:
            columns = range(1 if row == 12 else 0, 14 if row == 0 else 15)
        for column in columns:
            index[row, column] = len(index)
    edges = []
    for (row, column), site in index.items():
        if row % 2 == 0 and (row, column + 1) in index:
            edges.append((site, index[row, column + 1]))
        if (row + 1, column) in index:
            edges.append((site, index[row + 1, column]))
    return edges


def ising(steps: int, nx: int = 6, ny: int = 6, dt: float = 0.1) -> Problem:
    """
    Build Trotter steps of the transverse-field Ising model on an open grid.

    The Hamiltonian has the coupling -1 and the transverse field -0.5. The observable is Z on
    a central qubit.
    """
    n = nx * ny
    step = [("ZZ", edge, -2.0 * dt) for edge in grid_edges(nx, ny)]
    step += [("X", (q,), -1.0 * dt) for q in range(n)]
    params = {"nx": nx, "ny": ny, "dt": dt, "steps": steps}
    return Problem("pauli", n, step * steps, [("Z", (n // 2 - 1,), 1.0)], (), params)


def kicked_ising(steps: int, angle: float = 0.6, zz_angle: float = -math.pi / 2) -> Problem:
    """
    Build the kicked Ising circuit on the 127-qubit heavy-hexagonal lattice.

    Each step has an X rotation by `angle` on each qubit, and then a ZZ rotation by
    `zz_angle` on each coupling. With the default angle, the ZZ rotations are Clifford gates.
    """
    step = [("X", (q,), angle) for q in range(127)]
    step += [("ZZ", edge, zz_angle) for edge in heavy_hex_edges()]
    params = {"n": 127, "angle": angle, "zz_angle": zz_angle, "steps": steps}
    return Problem("pauli", 127, step * steps, [("Z", (62,), 1.0)], (), params)


def hubbard(steps: int, nx: int = 3, ny: int = 3, dt: float = 0.1) -> Problem:
    """
    Build Trotter steps of the Fermi-Hubbard model on an open grid.

    The hopping is 1 and the interaction is 2. Orbital `site` holds spin up and orbital
    `sites + site` holds spin down. The reference state is the Neel state. The observable is
    `1 - 2n` for spin up on the last site. In a step, the generators are in the order of
    their weight and then of their mode bitmask.
    """
    sites, hopping, interaction = nx * ny, 1.0, 2.0
    terms: dict[tuple[int, ...], float] = {}
    for a, b in grid_edges(nx, ny):
        for spin in range(2):
            p, q = a + spin * sites, b + spin * sites
            terms[2 * p, 2 * q + 1] = -hopping / 2
            terms[2 * p + 1, 2 * q] = hopping / 2
    for site in range(sites):
        up, down = (2 * site, 2 * site + 1), (2 * (sites + site), 2 * (sites + site) + 1)
        terms[up] = terms[down] = interaction / 4
        terms[up + down] = -interaction / 4
    ordered = sorted(terms.items(), key=lambda item: (len(item[0]), sum(1 << m for m in item[0])))
    step = [("M", modes, 2.0 * coefficient * dt) for modes, coefficient in ordered]
    neel = tuple(range(0, sites, 2)) + tuple(sites + s for s in range(1, sites, 2))
    params = {"nx": nx, "ny": ny, "t": hopping, "U": interaction, "dt": dt, "steps": steps}
    last = sites - 1
    observable = [("M", (2 * last, 2 * last + 1), -1.0)]
    return Problem("majorana", 2 * sites, step * steps, observable, neel, params)


def ucj(layers: int = 1, orbitals: int = 8, scale: float = 0.3, seed: int = 7) -> Problem:
    """
    Build a circuit with the structure of the unitary cluster Jastrow ansatz.

    Each layer has a network of Givens rotations, a density-density evolution, and the
    inverse network. The angles are reproducible random numbers. They do not come from a
    molecule. The observable is the density-density operator of the two frontier orbitals.
    """
    rng = random.Random(seed)
    half = orbitals // 2
    gates: list[tuple[str, tuple[int, ...], float]] = []
    for _ in range(layers):
        network = []
        for start in range(orbitals):
            for a in range(start % 2, orbitals - 1, 2):
                angle = rng.gauss(0.0, scale)
                for spin in range(2):
                    p = a + spin * orbitals
                    network += [
                        ("M", (2 * p, 2 * p + 2), angle),
                        ("M", (2 * p + 1, 2 * p + 3), angle),
                    ]
        diagonal = []
        for p in range(2 * orbitals):
            for q in range(p + 1, 2 * orbitals):
                if abs(p - q) in (1, orbitals):
                    modes = (2 * p, 2 * p + 1, 2 * q, 2 * q + 1)
                    diagonal.append(("M", modes, rng.gauss(0.0, scale)))
        gates += network + diagonal
        gates += [(name, modes, -angle) for name, modes, angle in reversed(network)]
    state = tuple(range(half)) + tuple(orbitals + p for p in range(half))
    observable = [("M", (2 * half - 2, 2 * half - 1, 2 * half, 2 * half + 1), 1.0)]
    params = {"orbitals": orbitals, "layers": layers, "scale": scale, "seed": seed}
    return Problem("majorana", 2 * orbitals, gates, observable, state, params)


PROBLEMS: dict[str, Callable[[int], Problem]] = {
    "ising": ising,
    "ising_small": partial(ising, nx=4, ny=4),
    "ising_large": partial(ising, nx=10, ny=10),
    "kicked_ising": kicked_ising,
    "kicked_ising_reference": partial(kicked_ising, angle=3 * math.pi / 16),
    "kicked_ising_generic": partial(kicked_ising, zz_angle=-1.2),
    "hubbard": hubbard,
    "hubbard_large": partial(hubbard, nx=6, ny=6),
    "ucj": ucj,
}
"""
The problem builders by name. The argument is the number of steps or layers.
"""


def to_qiskit(problem: Problem) -> Any:
    """
    Return a Pauli problem as a Qiskit circuit.
    """
    from qiskit import QuantumCircuit

    result = QuantumCircuit(problem.n_units)
    for label, units, angle in problem.gates:
        if label == "ZZ":
            result.rzz(angle, *units)
        else:
            getattr(result, f"r{label.lower()}")(angle, *units)
    return result


def export(problem: Problem, path: Path) -> None:
    """
    Write a problem to a JSON file for the packages that do not use Python.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(problem.__dict__) + "\n", encoding="utf-8")


def main() -> None:
    """
    Export one problem for each requested number of steps.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("problem", choices=PROBLEMS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("steps", type=int, nargs="+")
    args = parser.parse_args()
    for steps in args.steps:
        export(PROBLEMS[args.problem](steps), args.folder / f"{args.problem}_{steps}.json")


if __name__ == "__main__":
    main()
