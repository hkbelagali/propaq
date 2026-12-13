"""Compare compiled FAPP with Figure 3 using the circuit in Appendix B.

The independent reference stores all laboratory Pauli coefficients. Both
approximate runs use the same native sparse driver and differ only in frames.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import numpy as np
from scipy.linalg import expm

from propaq import Pauli

from .kernels import compile_kernels
from .model import FrameExpansion, LocalGate


class RunMetrics(TypedDict):
    """Record one native propagation and its reference error."""

    squared_hs_error: float
    native_seconds: float
    terms: int
    discarded_bound: float


def ising_step(n_units: int, strength: float, dt: float) -> list[LocalGate]:
    """Build odd then even state gates with open-boundary field weights."""
    matrices = np.asarray([Pauli.local_matrix(label) for label in range(4)], dtype=complex)
    paulis = np.asarray([np.kron(matrices[label // 4], matrices[label % 4]) for label in range(16)])
    gates = []
    for parity in (1, 0):
        for first in range(parity, n_units - 1, 2):
            second = first + 1
            left_weight = 1.0 if first == 0 else 0.5
            right_weight = 1.0 if second == n_units - 1 else 0.5
            hamiltonian = paulis[10] + strength * (
                left_weight * (1.05 * paulis[1] + 0.5 * paulis[2])
                + right_weight * (1.05 * paulis[4] + 0.5 * paulis[8])
            )
            unitary = expm(-1j * dt * hamiltonian)
            transformed = unitary.conj().T @ paulis @ unitary
            transfer = np.einsum("pij,qji->pq", paulis, transformed).real / 4
            # Unitary conjugation preserves identity exactly. Remove its roundoff.
            transfer[0, :] = 0.0
            transfer[:, 0] = 0.0
            transfer[0, 0] = 1.0
            gates.append(LocalGate((first, second), transfer))
    return gates


def exact_coefficients(n_units: int, center: int, gates: list[LocalGate]) -> np.ndarray:
    """Contract each physical transfer with a full untruncated coefficient tensor."""
    tensor = np.zeros(4**n_units)
    tensor[2 << (2 * center)] = 1.0
    tensor = tensor.reshape((4,) * n_units)
    for gate in reversed(gates):
        first, second = gate.sites
        axes = (n_units - 1 - second, n_units - 1 - first)
        block = np.moveaxis(tensor, axes, (0, 1))
        evolved = (gate.transfer @ block.reshape(16, -1)).reshape(block.shape)
        tensor = np.moveaxis(evolved, (0, 1), axes)
    np.testing.assert_allclose(np.sum(tensor * tensor), 1.0, atol=1e-10, rtol=0)
    return tensor


def squared_error(state: FrameExpansion, exact: np.ndarray) -> float:
    """Rotate the full reference into the retained frames and compare all entries."""
    keys, coefficients, frames = state._native.snapshot()
    tensor = exact.copy()
    n_units = exact.ndim
    for site, packed_frame in enumerate(frames):
        frame = np.asarray(packed_frame).reshape(4, 4)
        axis = n_units - 1 - site
        tensor = np.moveaxis(np.tensordot(frame.T, tensor, axes=(1, axis)), 0, axis)
    difference = tensor.ravel().copy()
    indices = [sum(word << (64 * index) for index, word in enumerate(key)) for key in keys]
    difference[np.asarray(indices, dtype=np.intp)] -= coefficients
    return float(difference @ difference)


def run_case(
    n_units: int, strength: float, time: float, dt: float, budgets: list[int]
) -> dict[str, object]:
    """Measure fixed and adaptive frames against the same exact Trotter evolution."""
    steps = round(time / dt)
    if abs(steps * dt - time) > 1e-12 or n_units < 2:
        raise ValueError("time must be a multiple of dt and the chain needs at least two sites")
    gates = ising_step(n_units, strength, dt) * steps
    center = n_units // 2
    started = perf_counter()
    exact = exact_coefficients(n_units, center, gates)
    exact_seconds = perf_counter() - started
    rows: list[dict[str, int | float | RunMetrics]] = []
    for budget in budgets:
        measurements: dict[str, RunMetrics] = {}
        for adapt in (False, True):
            state = FrameExpansion(Pauli(2 << (2 * center), n_units=n_units))
            prepared = state._prepare(list(reversed(gates)))
            started = perf_counter()
            state._native.propagate(prepared, budget=budget, adapt=adapt)
            seconds = perf_counter() - started
            error = squared_error(state, exact)
            if np.sqrt(error) > state.discarded_bound + 1e-9:
                raise AssertionError("measured error exceeds the accumulated truncation bound")
            label = "adaptive" if adapt else "fixed"
            measurements[label] = {
                "squared_hs_error": error,
                "native_seconds": seconds,
                "terms": state.term_count,
                "discarded_bound": state.discarded_bound,
            }
        fixed, adaptive = measurements["fixed"], measurements["adaptive"]
        row: dict[str, int | float | RunMetrics] = {
            "budget": budget,
            "fixed": fixed,
            "adaptive": adaptive,
            "error_gain": fixed["squared_hs_error"] / adaptive["squared_hs_error"],
            "runtime_ratio": adaptive["native_seconds"] / fixed["native_seconds"],
        }
        rows.append(row)
        print(json.dumps({"lambda": strength, "time": time, **row}), flush=True)
    return {
        "n_units": n_units,
        "lambda": strength,
        "time": time,
        "dt": dt,
        "gates": len(gates),
        "exact_seconds": exact_seconds,
        "rows": rows,
    }


def main() -> None:
    """Write measured Figure 3 comparisons and the compiler IR beside the example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=10)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--time", type=float, default=1.5)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--budgets", type=int, nargs="+", default=[256, 1024, 4096, 16384])
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results/ising.json")
    args = parser.parse_args()
    started = perf_counter()
    program = compile_kernels()
    compile_seconds = perf_counter() - started
    case = run_case(args.sites, args.strength, args.time, args.dt, args.budgets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "paper": "https://arxiv.org/abs/2611.11647",
                "host": platform.node(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "threads": 1,
                "dtype": "float64",
                "compile_seconds": compile_seconds,
                "case": case,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output.parent / "kernels.xdsl").write_text(str(program.ir) + "\n", encoding="utf-8")
    (args.output.parent / "kernels.ll").write_text(program.llvm_ir, encoding="utf-8")


if __name__ == "__main__":
    main()
