"""Measure steady backend propagation for Dirac and the checkout-only Weyl basis."""

import argparse
import ast
import hashlib
import json
import math
import os
import random
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from time import perf_counter

from propaq import (
    Circuit,
    Dirac,
    Propagator,
    Rotation,
    UniformNoiseModel,
    WeightTruncator,
    _rust_core,
)
from propaq.basis import Expansion


def load_weyl():
    """Load the existing Weyl fixture; this benchmark is checkout-only."""
    path = Path(__file__).resolve().parents[2] / "tests" / "basis_examples.py"
    spec = spec_from_file_location("propaq_benchmark_basis_examples", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Weyl basis fixture from {path}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Weyl


def main():
    """Run repeated backend calls after one warmup, excluding input lowering."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", choices=("dirac", "weyl"), default="dirac")
    parser.add_argument("--units", type=int)
    parser.add_argument("--gates", type=int)
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--noise", type=float)
    parser.add_argument("--weight-cutoff", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    units = args.units if args.units is not None else (4 if args.basis == "dirac" else 2)
    gates_count = args.gates if args.gates is not None else (16 if args.basis == "dirac" else 10)
    max_units, max_gates = (6, 20) if args.basis == "dirac" else (2, 12)
    if not 1 <= units <= max_units or not 1 <= gates_count <= max_gates or args.repeats < 1:
        parser.error(
            f"{args.basis} workload is bounded to 1..{max_units} units, 1..{max_gates} gates, and positive repeats"
        )
    if args.noise is not None and not 0 <= args.noise <= 1:
        parser.error("noise must be between zero and one")
    if args.weight_cutoff is not None and args.weight_cutoff < 0:
        parser.error("weight cutoff must be nonnegative")

    basis = Dirac if args.basis == "dirac" else load_weyl()
    rng = random.Random(24)
    width = basis.bits_per_unit() * units
    rotations = [
        Rotation(basis(rng.randrange(1, 1 << width), n_units=units), rng.uniform(-0.8, 0.8))
        for _ in range(gates_count)
    ]
    circuit = Circuit(rotations)
    raw_observable = Expansion(
        {
            basis(1, n_units=units): 1.0,
            basis(3, n_units=units): 0.35 - 0.12j,
            basis(7, n_units=units): -0.21j,
        }
    )
    observable = raw_observable + raw_observable.adjoint()
    noise = UniformNoiseModel(args.noise) if args.noise is not None else None
    truncation = WeightTruncator(args.weight_cutoff) if args.weight_cutoff is not None else None
    prop = Propagator(
        basis=basis,
        noise=noise,
        truncation=truncation,
        n_threads=args.threads,
        pin_threads=False,
    )
    _, terms, lowered = prop._inputs(observable, circuit)
    initial_state = 3 if units * basis.state_bits_per_unit() >= 2 else 0
    reference = prop.backend.expectation_value(terms, lowered, initial_state=initial_state)
    if not math.isfinite(reference.expectation_value):
        raise AssertionError("warmup expectation was not finite")
    timings = []
    for _ in range(args.repeats):
        start = perf_counter()
        result = prop.backend.expectation_value(terms, lowered, initial_state=initial_state)
        timings.append(perf_counter() - start)
        if result.n_terms != reference.n_terms or not math.isclose(
            result.expectation_value, reference.expectation_value, rel_tol=1e-10, abs_tol=1e-12
        ):
            raise AssertionError("steady backend result differs from warmup")

    from propaq.compiler.build import build_settings

    raw_settings = build_settings()
    if isinstance(raw_settings, dict):
        settings = raw_settings
    else:
        try:
            settings = json.loads(raw_settings)
        except json.JSONDecodeError:
            settings = dict(ast.literal_eval(raw_settings))
    action_artifact = (
        prop.module.program(units).module_ir.encode()
        if hasattr(prop.module, "program")
        else Path(prop.module.__file__).read_bytes()
    )
    report = {
        "basis": args.basis,
        "units": units,
        "dtype": terms.dtype,
        "gates": gates_count,
        "threads": args.threads,
        "affinity": sorted(os.sched_getaffinity(0)),
        "release": "native LLVM JIT",
        "python_version": sys.version,
        "expectation_value": reference.expectation_value,
        "n_terms": reference.n_terms,
        "peak_terms": max(reference.n_terms),
        "seconds": {"Custom action": median(timings)},
        "samples": {"Custom action": timings},
        "native_library": hashlib.sha256(Path(_rust_core.__file__).read_bytes()).hexdigest(),
        "action_library": hashlib.sha256(action_artifact).hexdigest(),
        "build_settings": settings,
        "noise": args.noise,
        "weight_cutoff": args.weight_cutoff,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(rendered)
    print(f"Peak terms {report['peak_terms']:,}; median {median(timings) * 1000:.3f} ms")
    if not args.out:
        print(rendered, end="")


if __name__ == "__main__":
    main()
