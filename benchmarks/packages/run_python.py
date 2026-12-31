"""
Time one case of another Python package in its own process.

The clock covers the public propagation call and the expectation value. It does not cover
the construction of the circuit or the observable.
"""

from __future__ import annotations

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1]))

import measure
from measure import Timed
from workloads import Problem, to_qiskit


def pauli_observable(problem: Problem) -> Any:
    """
    Return the observable of a Pauli problem as a Qiskit operator.
    """
    from qiskit.quantum_info import SparsePauliOp

    terms = [(label, list(units), value) for label, units, value in problem.observable]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=problem.n_units)


def monoprop(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Prepare monoprop in the basis of the problem.
    """
    state = list(problem.state)
    if problem.basis == "majorana":
        from monoprop import Circuit, ExpGate, MajoranaOperator, MajoranaPropagator

        modes = 2 * problem.n_units

        def operator(units: tuple[int, ...], coefficient: float) -> Any:
            phase = 1j if len(units) % 4 in (2, 3) else 1.0
            return MajoranaOperator({units: phase * coefficient}, num_modes=problem.n_units)

        gates = tuple(ExpGate(operator(units, 1.0)) for _, units, _ in problem.gates)
        angles = tuple(-angle / 2 for _, _, angle in problem.gates)
        circuit = Circuit(system_size=problem.n_units, gates=gates, parameters=angles)
        ((_, units, coefficient),) = problem.observable
        observable = operator(units, coefficient)
        kind, cutoff = MajoranaPropagator, modes
    else:
        from monoprop import PauliPropagator
        from monoprop.qiskit_conversion import from_qiskit_circuit, from_qiskit_operator

        circuit = from_qiskit_circuit(to_qiskit(problem), state)
        observable = from_qiskit_operator(pauli_observable(problem))
        kind, cutoff = PauliPropagator, problem.n_units

    def call() -> tuple[Any, float]:
        propagator = kind(observable, state, cutoff=cutoff, lower_atol=args.cutoff)
        propagator.propagate(circuit)
        return propagator, float(propagator.expectation_value())

    return call, lambda result: {"value": result[1], "final_terms": int(result[0].size())}


def pyrauli(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Prepare pyrauli with its parallel runtime.

    The Qiskit converter splits each rotation into several gates. The native rotation around a
    Pauli string is faster.
    """
    import pyrauli

    circuit = pyrauli.Circuit(problem.n_units)
    for label, units, angle in problem.gates:
        axis = ["I"] * problem.n_units
        for unit, pauli in zip(units, label, strict=True):
            axis[unit] = pauli
        circuit.rp(axis, angle)
    circuit.set_truncator(pyrauli.CoefficientTruncator(args.cutoff))
    circuit.set_truncate_policy(pyrauli.AlwaysAfterSplittingPolicy())
    observable = pyrauli.from_qiskit(pauli_observable(problem), reverse=True)

    def call() -> tuple[Any, float]:
        output = circuit.run(observable, runtime=pyrauli.par)
        return output, float(output.expectation_value())

    return call, lambda result: {"value": result[1], "final_terms": int(result[0].size())}


def pauli_prop(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Prepare pauli-prop, which uses one thread.
    """
    import pauli_prop

    gates = pauli_prop.circuit_to_rotation_gates(to_qiskit(problem))
    observable = pauli_observable(problem)

    def call() -> tuple[Any, float]:
        output, _ = pauli_prop.propagate_through_rotation_gates(
            observable, gates, max_terms=2_000_000_000, atol=args.cutoff, frame="h"
        )
        return output, float(output.coeffs[~output.paulis.x.any(axis=1)].sum().real)

    return call, lambda result: {"value": result[1], "final_terms": len(result[0])}


PACKAGES = {"monoprop": monoprop, "pyrauli": pyrauli, "pauli-prop": pauli_prop}


def main() -> None:
    """
    Run one case and append its record to the output file.
    """
    parser = measure.parser(main.__doc__)
    parser.add_argument("--package", choices=PACKAGES, required=True)
    args = parser.parse_args()
    if args.package == "pauli-prop":
        args.threads = 1
    for name in ("monoprop_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    # Two OpenMP threads on one core make each barrier wait for the scheduler.
    os.environ.update(OMP_PROC_BIND="close", OMP_PLACES="cores")
    identity = {"package": args.package, "version": version(args.package)}
    measure.measure(args, PACKAGES[args.package], identity)


if __name__ == "__main__":
    main()
