"""Compare native policy execution with compilation and input conversion excluded."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from benchmarks.engine_rates.compiled_policies import KeyFactor, MagnitudeCutoff, WeightFactor
from benchmarks.engine_rates.run import metadata
from propaq import Circuit, DepolarizingNoise, Expansion, Pauli, _rust_core
from propaq.noise import UniformNoiseModel
from propaq.propagators._backend import lower_circuit, to_backend
from propaq.truncation import CoefficientTruncator


def measure(
    output: Path, workers: int, count: int, layers: int, repeats: int, require_amr: bool
) -> None:
    """Write alternating repeated measurements with all setup outside the timed call."""
    if min(workers, count, layers, repeats) < 1 or count > 65536:
        raise ValueError("positive dimensions and at most 65536 terms are required")
    machine = metadata()
    if require_amr and (not machine["host"].startswith("amr-") or machine["physical_cores"] != 64):
        raise RuntimeError("this comparison requires 64 physical AMR cores")
    machine["policy_overhead_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    units, gamma, threshold = 65, 0.001, 1e-12
    observable = Expansion(
        {
            Pauli((2 << 128) | (index << 2) | 3, n_units=units): 1 + index / count
            for index in range(count)
        },
        basis=Pauli,
        n_units=units,
    )
    module = Pauli.compile()
    native_input = to_backend(observable, module, dtype="float64")
    native_circuit = lower_circuit(Circuit([[] for _ in range(layers)]), Pauli, module, units)
    descriptor = module.descriptor(units)
    expected = {
        key.bits.value: coefficient * math.exp(-gamma * key.weight() * layers)
        for key, coefficient in observable.items()
    }
    forced_term = WeightFactor(gamma)
    forced_term.evaluation_scope = "term"
    definitions = [
        ("builtin", UniformNoiseModel(gamma), CoefficientTruncator(threshold)),
        (
            "llvm_weight_table",
            WeightFactor(gamma).compile(Pauli, units),
            CoefficientTruncator(threshold),
        ),
        ("llvm_forced_term", forced_term.compile(Pauli, units), CoefficientTruncator(threshold)),
        ("llvm_key", KeyFactor(gamma).compile(Pauli, units), CoefficientTruncator(threshold)),
        ("llvm_cutoff", UniformNoiseModel(gamma), MagnitudeCutoff(threshold).compile(Pauli, units)),
        (
            "llvm_key_and_cutoff",
            KeyFactor(gamma).compile(Pauli, units),
            MagnitudeCutoff(threshold).compile(Pauli, units),
        ),
        (
            "llvm_depolarizing",
            DepolarizingNoise(-math.expm1(-gamma)).compile(Pauli, units),
            CoefficientTruncator(threshold),
        ),
    ]
    policies = {label: (noise, cutoff) for label, noise, cutoff in definitions}
    runner = _rust_core.RuntimePropagator(
        n_threads=workers, pin_threads=True, bounded_weight=module.bounded_weight
    )
    runner._set_compiled_basis(descriptor)

    def check(result: Any) -> None:
        actual = {
            sum(word << (64 * index) for index, word in enumerate(term.words)): coefficient
            for term, coefficient in result.items()
        }
        if actual.keys() != expected.keys():
            raise AssertionError("policy changed the retained keys")
        error = max(abs(actual[key] - value) for key, value in expected.items())
        if error > 2e-12:
            raise AssertionError(f"policy differs from the analytical result by {error}")

    labels = list(policies)
    samples: dict[str, list[float]] = {label: [] for label in labels}
    for label in labels:
        noise, cutoff = policies[label]
        runner.set_noise(noise)
        runner.set_truncation(cutoff)
        check(runner.propagate(native_input, native_circuit, filename=None))
    for repetition in range(repeats):
        order = labels if repetition % 2 == 0 else labels[::-1]
        for label in order:
            noise, cutoff = policies[label]
            runner.set_noise(noise)
            runner.set_truncation(cutoff)
            start = time.perf_counter()
            result = runner.propagate(native_input, native_circuit, filename=None)
            elapsed = time.perf_counter() - start
            samples[label].append(elapsed)
            check(result)
        print(
            json.dumps(
                {"repetition": repetition + 1, "samples_s": {k: v[-1] for k, v in samples.items()}}
            ),
            flush=True,
        )
    baseline = statistics.median(samples["builtin"])
    rows = []
    for label in labels:
        median = statistics.median(samples[label])
        rows.append(
            {
                "case": label,
                "samples_s": samples[label],
                "median_s": median,
                "min_s": min(samples[label]),
                "max_s": max(samples[label]),
                "relative_to_builtin": median / baseline,
                "overhead_percent": 100 * (median / baseline - 1),
                "noise_visits_per_allocated_core_s": count * layers / (workers * median),
            }
        )
    output.write_text(
        json.dumps(
            {
                "metadata": machine,
                "workers": workers,
                "terms": count,
                "units": units,
                "layers": layers,
                "repeats": repeats,
                "timing_scope": "native propagation including store setup and native output collection, excluding compilation and Python term conversion",
                "sample_order": "forward and reverse case order on alternating repetitions",
                "worker_pools": 1,
                "bounded_weight": module.bounded_weight,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    for row in rows:
        print(json.dumps(row), flush=True)


def main() -> None:
    """Run the comparison in the current physical CPU allocation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--terms", type=int, default=32768)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--require-amr", action="store_true")
    args = parser.parse_args()
    measure(args.output, args.workers, args.terms, args.layers, args.repeats, args.require_amr)


if __name__ == "__main__":
    main()
