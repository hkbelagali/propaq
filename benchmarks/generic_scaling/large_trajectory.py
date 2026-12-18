"""Compare frozen runtimes on an externally supplied large Dirac workload."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import time
from pathlib import Path

from benchmarks.generic_scaling.validate import load_runtime


def main() -> None:
    """Reproduce the existing periodic Hubbard trajectory without changing its basis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--basis-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.workers, args.repeats) < 1:
        parser.error("steps, workers and repeats must be positive")
    load_runtime(args.runtime)
    spec = importlib.util.spec_from_file_location("large_workload_basis", args.basis_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load workload basis from {args.basis_file}")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    from propaq import Circuit, CoefficientTruncator, Logger, Propagator, Rotation

    # The external fixture class has no static import path for type checking.
    class DiracFastSpinD2(fixture.DiracFast):  # type: ignore[name-defined]
        """Use the original workload's per-spin annihilator bound."""

        def keep(self):
            annihilators = self.bits[1::2]
            return annihilators[0::2].count() <= 2 and annihilators[1::2].count() <= 2

    basis = DiracFastSpinD2
    side = 6
    sites = side * side
    units = 2 * sites
    bonds = set()
    for y in range(side):
        for x in range(side):
            site = y * side + x
            for other in (y * side + (x + 1) % side, ((y + 1) % side) * side + x):
                bonds.add(tuple(sorted((site, other))))
    half = []
    for left, right in sorted(bonds):
        for spin in range(2):
            p, q = 2 * left + spin, 2 * right + spin
            half.append(Rotation(basis((1 << (2 * p)) | (2 << (2 * q)), n_units=units), -0.1))
    for site in range(sites):
        half.append(Rotation(basis(15 << (4 * site), n_units=units), 0.1))
    step = half + half[::-1]
    observable = basis(15, n_units=units)
    for site in range(1, sites):
        observable = observable + basis(15 << (4 * site), n_units=units)
    initial_state = 15
    options = {
        "basis": basis,
        "truncation": [CoefficientTruncator(1e-4)],
        "n_threads": args.workers,
    }
    warm = Propagator(**options)
    warm.expectation_value(observable, Circuit(step), initial_state=initial_state)
    if args.log is not None:
        options["logger"] = Logger(str(args.log), 1)
    propagator = Propagator(**options)
    circuit = Circuit(step * args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "tag": args.tag,
        "host": os.uname().nodename,
        "affinity": sorted(os.sched_getaffinity(0)),
        "cpu_model": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "runtime_sha256": hashlib.sha256(args.runtime.read_bytes()).hexdigest(),
        "basis_sha256": hashlib.sha256(args.basis_file.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "steps": args.steps,
        "workers": args.workers,
        "gates": len(step) * args.steps,
    }
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"metadata": metadata}) + "\n")
        output.flush()
        for repeat in range(args.repeats):
            started = time.perf_counter()
            result = propagator.expectation_value(observable, circuit, initial_state=initial_state)
            seconds = time.perf_counter() - started
            record = {
                **metadata,
                "repeat": repeat,
                "seconds": seconds,
                "final_terms": int(result.n_terms[-1]),
                "peak_terms": int(max(result.n_terms)),
                "expectation": float(result.expectation_value.real),
                "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            }
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
