"""
Compute exact expectation values of small problems with a state vector.

The Jordan-Wigner transformation maps mode `2k` to X and mode `2k + 1` to Y on qubit `k`,
with Z on all qubits below `k`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from workloads import PROBLEMS, Problem


def pauli_masks(label: str, units: tuple[int, ...]) -> tuple[int, int, complex]:
    """
    Return the x mask, the z mask, and the phase of a generator.

    The generator is the phase times the product of all X operators and then all Z operators.
    """
    x = z = 0
    phase = 1 + 0j
    if label != "M":
        for letter, unit in zip(label, units):
            x |= (letter in "XY") << unit
            z |= (letter in "ZY") << unit
            phase *= 1j if letter == "Y" else 1
        return x, z, phase
    for mode in units:
        qubit = mode // 2
        x_mode = 1 << qubit
        z_mode = (1 << (qubit + mode % 2)) - 1
        # The X operators of this mode move left through the Z operators of the product.
        phase *= (1j if mode % 2 else 1) * (-1) ** (z & x_mode).bit_count()
        x ^= x_mode
        z ^= z_mode
    return x, z, phase * (1j if len(units) % 4 in (2, 3) else 1)


def expectation(problem: Problem) -> float:
    """
    Return the exact expectation value of a problem.
    """
    index = np.arange(1 << problem.n_units, dtype=np.uint32)
    parity: dict[int, np.ndarray] = {}

    def apply(label: str, units: tuple[int, ...], vector: np.ndarray) -> np.ndarray:
        x, z, phase = pauli_masks(label, units)
        if z not in parity:
            parity[z] = 1.0 - 2.0 * (np.bitwise_count(index & np.uint32(z)) & 1)
        return phase * (parity[z] * vector)[index ^ np.uint32(x)]

    state = np.zeros(len(index), dtype=complex)
    state[problem.state_bits] = 1.0
    for label, units, angle in problem.gates:
        state = np.cos(angle / 2) * state - 1j * np.sin(angle / 2) * apply(label, units, state)
    value = sum(
        c * np.vdot(state, apply(label, units, state)) for label, units, c in problem.observable
    )
    return float(np.real(value))


def main() -> None:
    """
    Write the exact values of the selected problems to a JSON file.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", help="a problem and its steps, such as hubbard:6")
    args = parser.parse_args()
    values = {}
    for case in args.cases:
        name, steps = case.split(":")
        values[case] = expectation(PROBLEMS[name](int(steps)))
        print(case, values[case], flush=True)
    args.output.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
