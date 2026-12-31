"""
Time one propaq case in its own process and append one JSON record.

The runner uses only the named interface that every release supports. `PYTHONPATH`
selects the release. One process runs one case, so the peak memory belongs to that case.
The clock covers the public call. It does not cover the construction of the circuit. The
first call is a separate field, because it can include the compilation of a basis.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

import measure
import propaq
from measure import Timed
from propaq import (
    CoefficientTruncator,
    MajoranaCircuit,
    MajoranaMonomial,
    MajoranaPropagator,
    MajoranaRotation,
    MajoranaTermSum,
    PauliCircuit,
    PauliPropagator,
    PauliRotation,
    PauliString,
    PauliTermSum,
    WeightTruncator,
)
from propaq.noise import UniformNoiseModel
from workloads import Problem, to_qiskit


def term(problem: Problem, label: str, units: tuple[int, ...]) -> Any:
    """
    Return a generator of a problem as a named propaq term.
    """
    if label == "M":
        return MajoranaMonomial(sum(1 << mode for mode in units), 2 * problem.n_units)
    x = sum(1 << q for q, letter in zip(units, label) if letter in "XY")
    z = sum(1 << q for q, letter in zip(units, label) if letter in "ZY")
    return PauliString(x, z, problem.n_units)


def observable(problem: Problem) -> Any:
    """
    Return the observable of a problem as a named term sum.
    """
    terms = MajoranaTermSum() if problem.basis == "majorana" else PauliTermSum()
    for label, units, coefficient in problem.observable:
        terms.add(term(problem, label, units), coefficient)
    return terms


def circuit(problem: Problem, by_type: bool = False) -> Any:
    """
    Return the gates of a problem as a named circuit.

    Args:
        problem: The problem to convert.
        by_type: Whether consecutive gates with the same label share one layer. Noise acts
            after each layer. Without this option, each gate has its own layer.
    """
    if problem.basis == "majorana":
        layers = [[MajoranaRotation(term(problem, g, u), a)] for g, u, a in problem.gates]
        return MajoranaCircuit(layers, 2 * problem.n_units)
    groups = (
        groupby(problem.gates, key=itemgetter(0))
        if by_type
        else ((g[0], [g]) for g in problem.gates)
    )
    return PauliCircuit(
        [[PauliRotation(term(problem, g, u), a) for g, u, a in gates] for _, gates in groups]
    )


def truncation(args: argparse.Namespace) -> list[Any]:
    """
    Return the truncators that the arguments select.
    """
    policy: list[Any] = []
    if args.weight is not None:
        policy.append(WeightTruncator(args.weight))
    if args.cutoff is not None:
        policy.append(CoefficientTruncator(args.cutoff))
    return policy


def propagate(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Time `expectation_value` with the selected truncation and noise.
    """
    kind = MajoranaPropagator if problem.basis == "majorana" else PauliPropagator
    noise = UniformNoiseModel(args.noise) if args.noise else None
    propagator = kind(noise=noise, truncation=truncation(args), n_threads=args.threads)
    terms, gates = observable(problem), circuit(problem, by_type=args.noise > 0)

    def call() -> Any:
        return propagator.expectation_value(terms, gates, initial_state=problem.state_bits)

    def describe(result: Any) -> dict[str, Any]:
        counts = list(result.n_terms)
        return {
            "value": float(result.expectation_value),
            "final_terms": int(counts[-1]),
            "peak_terms": int(max(counts)),
            "term_gates": int(sum(counts)),
        }

    return call, describe


def surrogate(args: argparse.Namespace, problem: Problem) -> Any:
    """
    Return a surrogate propagator and a circuit with one parameter for each gate type.
    """
    from propaq import PauliSurrogatePropagator, SurrogatePauliCircuit
    from propaq.circuits import SurrogateRotation

    index = {"X": 0, "ZZ": 1}
    layers = [[SurrogateRotation(term(problem, g, u), index[g])] for g, u, _ in problem.gates]
    propagator = PauliSurrogatePropagator(truncation=truncation(args), n_threads=args.threads)
    return propagator, SurrogatePauliCircuit(layers)


def surrogate_build(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Time the construction of a surrogate model.
    """
    propagator, gates = surrogate(args, problem)
    terms = observable(problem)
    point = [problem.gates[-1][2], problem.gates[0][2]]
    return (
        lambda: propagator.build(terms, gates, initial_state=problem.state_bits),
        lambda model: {"value": float(model.evaluate(point)), "final_terms": int(model.n_terms)},
    )


def surrogate_evaluate(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Time the evaluation of a surrogate model at 256 parameter points.
    """
    propagator, gates = surrogate(args, problem)
    model = propagator.build(observable(problem), gates, initial_state=problem.state_bits)
    points = [[-0.2 + 0.001 * i, -0.3 + 0.001 * i] for i in range(256)]
    return (
        lambda: model.evaluate_batch(points),
        lambda values: {"value": float(sum(values)), "final_terms": int(model.n_terms)},
    )


def import_qiskit(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Time the conversion of a Qiskit circuit.
    """
    source = to_qiskit(problem)
    return (
        lambda: PauliCircuit.from_qiskit(source),
        lambda result: {"rotations": sum(len(layer) for layer in result.layers)},
    )


def hybrid(args: argparse.Namespace, problem: Problem) -> Timed:
    """
    Time the contraction of a propagated observable with a matrix product state.
    """
    import quimb.tensor as qtn
    from propaq.hybrid import hybrid_expectation_value

    propagator = PauliPropagator(truncation=truncation(args), n_threads=args.threads)
    terms = propagator.propagate(observable(problem), circuit(problem))
    state = qtn.MPS_rand_state(problem.n_units, bond_dim=16, seed=11, dtype="complex128")
    return (
        lambda: hybrid_expectation_value(terms, state),
        lambda value: {"value": float(value), "final_terms": len(terms)},
    )


TASKS: dict[str, Callable[[argparse.Namespace, Problem], Timed]] = {
    "propagate": propagate,
    "surrogate_build": surrogate_build,
    "surrogate_evaluate": surrogate_evaluate,
    "import_qiskit": import_qiskit,
    "hybrid": hybrid,
}


def main() -> None:
    """
    Run one case and append its record to the output file.
    """
    parser = measure.parser(main.__doc__)
    parser.add_argument("--task", choices=TASKS, default="propagate")
    parser.add_argument("--weight", type=int)
    parser.add_argument("--noise", type=float, default=0.0)
    args = parser.parse_args()
    site = Path(propaq.__file__).parents[1]
    commit = site / "SOURCE_COMMIT"
    identity = {
        "package": "propaq",
        "version": site.name,
        "commit": commit.read_text().strip() if commit.exists() else None,
    }
    measure.measure(args, TASKS[args.task], identity)


if __name__ == "__main__":
    main()
