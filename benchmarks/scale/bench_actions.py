"""Compare compiled actions with the checkout's specialized propagators."""

import argparse
import ast
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from propaq import (
    Logger,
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
    _rust_core,
)


def main():
    """Measure warm backend calls, excluding Python input conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", choices=("pauli", "majorana"), default="pauli")
    parser.add_argument("--units", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--gates", type=int, default=22)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--clifford-frame", action="store_true")
    parser.add_argument(
        "--implementation",
        choices=("both", "rotation", "specialized", "action"),
        default="both",
        help="rotation selects the compiled Clifford-frame rotation path",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()
    if min(args.units, args.repeats, args.gates, args.threads) < 1:
        parser.error("units, repeats, gates, and threads must be positive")
    rng = random.Random(24)
    n = args.units
    gates = [(rng.randrange(1, 1 << (2 * n)), rng.uniform(-1, 1)) for _ in range(args.gates)]
    native_class, term_sum, circuit_class, rotation_class = (
        (PauliPropagator, PauliTermSum, PauliCircuit, PauliRotation)
        if args.basis == "pauli"
        else (MajoranaPropagator, MajoranaTermSum, MajoranaCircuit, MajoranaRotation)
    )

    def native_term(bits):
        if args.basis == "majorana":
            return MajoranaMonomial(bits, 2 * n)
        x = sum(((bits >> (2 * i)) & 1) << i for i in range(n))
        z = sum(((bits >> (2 * i + 1)) & 1) << i for i in range(n))
        return PauliString(x, z, n)

    implementations = []
    settings = {}
    if args.implementation in {"both", "specialized"}:
        native_terms = term_sum({native_term(2): 1.0})
        native_circuit = circuit_class(
            [rotation_class(native_term(bits), angle) for bits, angle in gates],
            **({"n_modes": 2 * n} if args.basis == "majorana" else {}),
        )
        implementations.append(("Specialized", native_class, native_terms, native_circuit))
    if args.implementation in {"action", "rotation", "both"}:
        from propaq import Circuit, Majorana, Pauli, Propagator, Rotation
        from propaq.compiler.build import build_settings

        basis = Pauli if args.basis == "pauli" else Majorana
        clifford_frame = args.clifford_frame or args.implementation == "rotation"
        action = Propagator(
            basis=basis,
            clifford_frame=clifford_frame,
            n_threads=args.threads,
            pin_threads=False,
        )
        circuit = Circuit([Rotation(basis(bits, n_units=n), angle) for bits, angle in gates])
        _, action_terms, action_circuit = action._inputs(basis(2, n_units=n), circuit)
        implementations.append(
            (
                "Compiled rotation" if clifford_frame else "Generic action",
                lambda **kw: Propagator(basis=basis, clifford_frame=clifford_frame, **kw).backend,
                action_terms,
                action_circuit,
            )
        )
        raw_settings = build_settings()
        if isinstance(raw_settings, dict):
            parsed_settings = raw_settings
        else:
            try:
                parsed_settings = json.loads(raw_settings)
            except json.JSONDecodeError:
                parsed_settings = dict(ast.literal_eval(raw_settings))
        from propaq import _rust_core

        action_artifact = (
            action.module.program(n).module_ir.encode()
            if hasattr(action.module, "program")
            else Path(action.module.__file__).read_bytes()
        )
        settings = {
            "build_settings": parsed_settings,
            "core": hashlib.sha256(Path(_rust_core.__file__).read_bytes()).hexdigest(),
            "action_library": hashlib.sha256(action_artifact).hexdigest(),
            "clifford_frame": action.clifford_frame,
        }
    backends = [
        (label, factory(n_threads=args.threads, pin_threads=False), terms, rotations)
        for label, factory, terms, rotations in implementations
    ]
    _, prop, terms, rotations = backends[0]
    reference = prop.expectation_value(terms, rotations, initial_state=0)
    timings = {label: [] for label, *_ in backends}
    for repeat in range(args.repeats + 1):
        for label, prop, terms, rotations in backends[:: 1 if repeat % 2 else -1]:
            start = perf_counter()
            result = prop.expectation_value(terms, rotations, initial_state=0)
            elapsed = perf_counter() - start
            assert math.isclose(
                result.expectation_value, reference.expectation_value, abs_tol=1e-12
            )
            assert result.n_terms == reference.n_terms
            if repeat:
                timings[label].append(elapsed)
    print(f"Peak terms {max(reference.n_terms):,}")
    for label, samples in timings.items():
        print(f"{label}: {median(samples) * 1000:.3f} ms")
    report = {
        "basis": args.basis,
        "units": n,
        "dtype": terms.dtype,
        "gates": args.gates,
        "threads": args.threads,
        "implementation": args.implementation,
        "affinity": sorted(os.sched_getaffinity(0)),
        "release": "cargo --release",
        "python_version": sys.version,
        "expectation_value": reference.expectation_value,
        "n_terms": reference.n_terms,
        "peak_terms": max(reference.n_terms),
        "seconds": {label: median(samples) for label, samples in timings.items()},
        "samples": timings,
        "native_library": hashlib.sha256(Path(_rust_core.__file__).read_bytes()).hexdigest(),
        **settings,
    }
    if args.profile_dir:
        args.profile_dir.mkdir(parents=True, exist_ok=True)
        report["phases"] = {}
        for label, factory, terms, rotations in implementations:
            path = args.profile_dir / f"{args.basis}-{label.replace(' ', '-')}.jsonl"
            prop = factory(n_threads=args.threads, pin_threads=False, logger=Logger(str(path)))
            prop.expectation_value(terms, rotations, initial_state=0)
            report["phases"][label] = next(
                event
                for line in path.read_text().splitlines()
                if (event := json.loads(line))["event"] == "engine_phases"
            )
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
