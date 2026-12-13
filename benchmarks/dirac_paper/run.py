"""Reproduce selected fermionic results and test a separate small Weyl model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm

from benchmarks.dirac_paper.model import (
    TwoPerSpeciesDirac,
    free_hamiltonian,
    free_matrix,
    free_step,
    interacting_step,
    sector_reference,
)
from benchmarks.engine_rates.bases import Weyl
from benchmarks.engine_rates.reference import dense
from benchmarks.engine_rates.run import metadata
from propaq import Circuit, Dirac, Expansion, Propagator, Rotation, WeightTruncator


def free_densities(observable: Expansion, sites: int) -> np.ndarray:
    """Read one-particle diagonal matrix elements of the propagated density operator."""
    constant = complex(observable.terms.get(Dirac(0, n_units=sites), 0j))
    values = np.array(
        [
            constant + complex(observable.terms.get(Dirac(3 << (2 * site), n_units=sites), 0j))
            for site in range(sites)
        ]
    )
    if np.max(np.abs(values.imag)) > 1e-9:
        raise AssertionError("single-particle densities acquired imaginary components")
    return values.real


def free_curve(
    *, rows: int, columns: int, doublons: int, steps: int, dt: float, workers: int
) -> dict[str, Any]:
    """Propagate the spin-factorized free quench and compare two independent references."""
    sites = rows * columns
    if not 1 <= doublons <= columns:
        raise ValueError("initial doublons must fit the first-row stripe")
    setup_start = time.perf_counter()
    initial = tuple(range(doublons))
    operator = Expansion(
        {Dirac(3 << (2 * site), n_units=sites): 1.0 for site in initial}, basis=Dirac, n_units=sites
    )
    backend = Propagator(
        basis=Dirac, truncation=WeightTruncator(1), n_threads=workers, pin_threads=False
    )
    backend.propagate(operator, Circuit([]))
    inverse = free_step(rows, columns, dt, inverse=True)
    unitary = free_matrix(rows, columns, dt)
    values, vectors = np.linalg.eigh(free_hamiltonian(rows, columns))
    transformed = vectors.conj().T[:, initial]
    amplitudes = np.eye(sites, dtype=complex)[:, initial]
    setup_s = time.perf_counter() - setup_start
    records = []
    revival = None
    for step in range(steps + 1):
        clock = time.perf_counter()
        if step:
            operator = backend.propagate(operator, inverse)
        propagation_s = time.perf_counter() - clock
        if step:
            amplitudes = unitary @ amplitudes
        current_time = step * dt
        clock = time.perf_counter()
        densities = free_densities(operator, sites)
        readout_s = time.perf_counter() - clock
        reference = np.sum(np.abs(amplitudes) ** 2, axis=1)
        exact_amplitudes = vectors @ (np.exp(-1j * current_time * values)[:, None] * transformed)
        exact = np.sum(np.abs(exact_amplitudes) ** 2, axis=1)
        error = float(np.max(np.abs(densities - reference)))
        if error > 1e-9 or abs(float(np.sum(densities)) - doublons) > 1e-8:
            raise AssertionError("Dirac free dynamics differ from the dense Trotter reference")
        records.append(
            {
                "time": current_time,
                "doublons": float(densities @ densities),
                "trotter_reference": float(reference @ reference),
                "exact_hamiltonian": float(exact @ exact),
                "max_density_error": error,
                "terms": len(operator.terms),
                "propagation_s": propagation_s,
                "readout_s": readout_s,
            }
        )
        if current_time < 2 * math.pi < current_time + dt and step < steps:
            partial = 2 * math.pi - current_time
            clock = time.perf_counter()
            probe = backend.propagate(operator, free_step(rows, columns, partial, inverse=True))
            probe_s = time.perf_counter() - clock
            probe_density = free_densities(probe, sites)
            probe_amplitudes = free_matrix(rows, columns, partial) @ amplitudes
            probe_ref = np.sum(np.abs(probe_amplitudes) ** 2, axis=1)
            if np.max(np.abs(probe_density - probe_ref)) > 1e-9:
                raise AssertionError("the revival probe differs from its Trotter reference")
            revival = {
                "time": 2 * math.pi,
                "doublons": float(probe_density @ probe_density),
                "trotter_reference": float(probe_ref @ probe_ref),
                "exact_hamiltonian": float(doublons),
                "propagation_s": probe_s,
            }
    return {
        "case": "free_hubbard",
        "rows": rows,
        "columns": columns,
        "doublons_initial": doublons,
        "workers": workers,
        "dt": dt,
        "gates_per_step": sum(map(len, inverse.layers)),
        "setup_s": setup_s,
        "records": records,
        "revival": revival,
        "method": "Dirac one-body density propagation with exact independent-spin factorization",
    }


def interacting_curve(*, interaction: float, steps: int, dt: float, workers: int) -> dict[str, Any]:
    """Check a reduced two-doublon quench with an exact per-species cutoff."""
    rows = columns = 2
    sites, modes = 4, 8
    setup_start = time.perf_counter()
    hamiltonian, unitary, doublon_diagonal, states = sector_reference(
        rows, columns, interaction, dt
    )
    initial_mask = 3 | (3 << sites)
    state = np.zeros(len(states), dtype=complex)
    state[states.index(initial_mask)] = 1
    initial_vector = state.copy()
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    spectral_initial = eigenvectors.conj().T @ initial_vector
    basis = TwoPerSpeciesDirac
    operator = Expansion(
        {
            basis(3 << (2 * site) | 3 << (2 * (site + sites)), n_units=modes): 1.0
            for site in range(sites)
        },
        basis=basis,
        n_units=modes,
    )
    backend = Propagator(basis=basis, n_threads=workers, pin_threads=False)
    backend.propagate(operator, Circuit([]))
    step_circuit, _ = interacting_step(basis, rows, columns, interaction, dt)
    setup_s = time.perf_counter() - setup_start
    records = []
    for step in range(steps + 1):
        clock = time.perf_counter()
        if step:
            operator = backend.propagate(operator, step_circuit)
        propagation_s = time.perf_counter() - clock
        if step:
            state = unitary @ state
        clock = time.perf_counter()
        result = backend.expectation_value(operator, Circuit([]), initial_state=initial_mask)
        readout_s = time.perf_counter() - clock
        reference = float(np.sum(np.abs(state) ** 2 * doublon_diagonal))
        exact_state = eigenvectors @ (np.exp(-1j * step * dt * eigenvalues) * spectral_initial)
        exact = float(np.sum(np.abs(exact_state) ** 2 * doublon_diagonal))
        if abs(result.expectation_value - reference) > 2e-9:
            raise AssertionError(
                "species-truncated interacting dynamics differ from the exact Trotter reference"
            )
        records.append(
            {
                "time": step * dt,
                "doublons": result.expectation_value,
                "trotter_reference": reference,
                "exact_hamiltonian": exact,
                "terms": len(operator.terms),
                "propagation_s": propagation_s,
                "readout_s": readout_s,
            }
        )
    return {
        "case": "interacting_hubbard_reduced",
        "rows": rows,
        "columns": columns,
        "U": interaction,
        "doublons_initial": 2,
        "workers": workers,
        "dt": dt,
        "sector_dimension": len(states),
        "gates_per_step": sum(map(len, step_circuit.layers)),
        "setup_s": setup_s,
        "records": records,
        "method": "Direct Dirac observable propagation with exact per-species weight cutoff two",
    }


def weyl_curve(*, steps: int, dt: float, workers: int) -> dict[str, Any]:
    """Test a separate three-qudit clock model against dense matrix dynamics."""
    setup_start = time.perf_counter()
    units = 3
    generators = [(Weyl(1 << (4 * site), n_units=units), 1.0) for site in range(units)]
    generators += [
        (Weyl((4 << (4 * site)) | (12 << (4 * ((site + 1) % units))), n_units=units), 0.7)
        for site in range(units)
    ]
    matrices = [dense(generator) for generator, _ in generators]
    half = [Rotation(generator, coefficient * dt) for generator, coefficient in generators]
    step_circuit = Circuit(half + half[::-1])
    propagators = [
        expm(-0.25j * coefficient * dt * (matrix + matrix.conj().T))
        for matrix, (_, coefficient) in zip(matrices, generators, strict=True)
    ]
    unitary = np.eye(4**units, dtype=complex)
    for gate in (*propagators, *propagators[::-1]):
        unitary = gate @ unitary
    operator = 0.5 * Weyl(4, n_units=units) + 0.5 * Weyl(12, n_units=units)
    observable_matrix = dense(operator)
    state = np.zeros(4**units, dtype=complex)
    state[0] = 1
    backend = Propagator(basis=Weyl, n_threads=workers, pin_threads=False)
    backend.propagate(operator, Circuit([]))
    setup_s = time.perf_counter() - setup_start
    records = []
    for step in range(steps + 1):
        clock = time.perf_counter()
        if step:
            operator = backend.propagate(operator, step_circuit)
        propagation_s = time.perf_counter() - clock
        if step:
            state = unitary @ state
        clock = time.perf_counter()
        result = backend.expectation_value(operator, Circuit([]), initial_state=0)
        readout_s = time.perf_counter() - clock
        reference = float(np.vdot(state, observable_matrix @ state).real)
        if abs(result.expectation_value - reference) > 2e-9:
            raise AssertionError("Weyl dynamics differ from the dense reference")
        records.append(
            {
                "time": step * dt,
                "value": result.expectation_value,
                "trotter_reference": reference,
                "terms": len(operator.terms),
                "propagation_s": propagation_s,
                "readout_s": readout_s,
            }
        )
    return {
        "case": "weyl_clock_separate_control",
        "qudits": units,
        "local_dimension": 4,
        "workers": workers,
        "dt": dt,
        "gates_per_step": sum(map(len, step_circuit.layers)),
        "setup_s": setup_s,
        "records": records,
        "method": "Direct Weyl observable propagation, not a result from the fermionic paper",
    }


def main() -> None:
    """Save each completed curve and its reference values without replacing data."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--weyl-steps", type=int, default=10)
    parser.add_argument("--doublons", type=int, nargs="+", default=[2, 6])
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("free", "interacting", "weyl"),
        default=["free", "interacting", "weyl"],
    )
    parser.add_argument("--require-amr", action="store_true")
    args = parser.parse_args()
    machine = metadata()
    for name, filename in (("paper_runner_sha256", "run.py"), ("model_sha256", "model.py")):
        machine[name] = hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
    if args.require_amr and (
        not machine["host"].startswith("amr-") or machine["physical_cores"] != 64
    ):
        raise RuntimeError("paper validation requires a 64-core AMR allocation")
    if (
        not 1 <= args.workers <= machine["physical_cores"]
        or min(args.steps, args.weyl_steps) < 1
        or not math.isfinite(args.dt)
        or args.dt <= 0
    ):
        raise ValueError("invalid workers, time step or step count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"metadata": machine}) + "\n")
        output.flush()
        for case in args.cases:
            if case == "free":
                for doublons in args.doublons:
                    result = free_curve(
                        rows=6,
                        columns=6,
                        doublons=doublons,
                        steps=args.steps,
                        dt=args.dt,
                        workers=args.workers,
                    )
                    output.write(json.dumps(result) + "\n")
                    output.flush()
            elif case == "interacting":
                for interaction in (1.0, 8.0):
                    result = interacting_curve(
                        interaction=interaction, steps=args.steps, dt=args.dt, workers=args.workers
                    )
                    output.write(json.dumps(result) + "\n")
                    output.flush()
            else:
                result = weyl_curve(steps=args.weyl_steps, dt=args.dt, workers=args.workers)
                output.write(json.dumps(result) + "\n")
                output.flush()


if __name__ == "__main__":
    main()
