"""Measure equivalent policy rules without including compilation in steady-state times."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from benchmarks.engine_rates.run import metadata
from propaq import Circuit, Expansion, Pauli, Propagator
from propaq.noise import CompiledNoise, UniformNoiseModel
from propaq.policies import PolicyTerm, u64
from propaq.truncation import CoefficientTruncator, CompiledTruncator


class WeightFactor(CompiledNoise):
    """Match the built-in exponential factor."""

    def __init__(self, gamma: float) -> None:
        """Set the common rate used by all comparison cases."""
        self.gamma = gamma

    def factor(self, term: PolicyTerm) -> float:
        """Return the analytical exponential factor."""
        return math.exp(-self.gamma * term.weight)


class KeyFactor(CompiledNoise):
    """Use the same factor on the high-word support of this workload."""

    def __init__(self, gamma: float) -> None:
        """Set the rate for terms with the benchmark's high-word support."""
        self.gamma = gamma

    def factor(self, term: PolicyTerm) -> float:
        """Read the high key word before applying the common damping rule."""
        if term.words[2] != u64(0):
            return math.exp(-self.gamma * term.weight)
        return 1.0


class MagnitudeCutoff(CompiledTruncator):
    """Match a built-in magnitude cutoff at initial admission and reclaim."""

    def __init__(self, threshold: float) -> None:
        """Set the common magnitude threshold."""
        self.threshold = threshold

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        """Keep the same magnitudes as the built-in cutoff."""
        return magnitude >= self.threshold


def measure(
    output: Path, *, workers: int, terms: int, layers: int, repeat: int, require_amr: bool
) -> None:
    """Write repeated end-to-end measurements after compiling each policy once."""
    machine = metadata()
    if min(workers, terms, layers, repeat) < 1 or terms > 65536:
        raise ValueError("positive dimensions and at most 65536 terms are required")
    if require_amr and (not machine["host"].startswith("amr-") or machine["physical_cores"] != 64):
        raise RuntimeError("this comparison requires a 64-core AMR allocation")
    gamma, threshold, units = 0.001, 1e-12, 65
    observable = Expansion(
        {
            Pauli((2 << 128) | (index << 2) | 3, n_units=units): 1 + index / terms
            for index in range(terms)
        },
        basis=Pauli,
        n_units=units,
    )
    circuit = Circuit([[] for _ in range(layers)])
    expected = {
        key: coefficient * math.exp(-gamma * key.weight() * layers)
        for key, coefficient in observable.items()
    }
    rows: list[dict[str, Any]] = []
    for label, definition, compiled_cutoff in [
        ("builtin_weight", None, False),
        ("compiled_weight", WeightFactor(gamma), False),
        ("compiled_key", KeyFactor(gamma), False),
        ("compiled_key_and_cutoff", KeyFactor(gamma), True),
    ]:
        start = time.perf_counter()
        noise = UniformNoiseModel(gamma) if definition is None else definition.compile(Pauli, units)
        cutoff = (
            MagnitudeCutoff(threshold).compile(Pauli, units)
            if compiled_cutoff
            else CoefficientTruncator(threshold)
        )
        propagator = Propagator(basis=Pauli, noise=noise, truncation=cutoff, n_threads=workers)
        setup = time.perf_counter() - start
        samples = []
        for trial in range(repeat + 1):
            start = time.perf_counter()
            actual = propagator.propagate(observable, circuit)
            elapsed = time.perf_counter() - start
            if actual.terms.keys() != expected.keys():
                raise AssertionError("policy comparison changed the retained keys")
            error = max(abs(actual.terms[key] - value) for key, value in expected.items())
            if error > 2e-12:
                raise AssertionError(f"policy result differs from formula by {error}")
            if trial:
                samples.append(elapsed)
        median = statistics.median(samples)
        row = {
            "case": label,
            "setup_s": setup,
            "samples_s": samples,
            "median_s": median,
            "min_s": min(samples),
            "max_s": max(samples),
            "noise_term_visits": terms * layers,
            "noise_term_visits_per_allocated_core_s": terms * layers / (workers * median),
            "retained_terms": len(expected),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    output.write_text(
        json.dumps(
            {
                "metadata": machine,
                "workers": workers,
                "terms": terms,
                "layers": layers,
                "units": units,
                "rows": rows,
                "timing_scope": "public propagation including term conversion, excluding setup",
                "rate_scope": "noise input visits, not emitted or retained updates",
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    """Run the controlled comparison in the current CPU allocation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--terms", type=int, default=32768)
    parser.add_argument("--layers", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--require-amr", action="store_true")
    args = parser.parse_args()
    measure(
        args.output,
        workers=args.workers,
        terms=args.terms,
        layers=args.layers,
        repeat=args.repeat,
        require_amr=args.require_amr,
    )


if __name__ == "__main__":
    main()
