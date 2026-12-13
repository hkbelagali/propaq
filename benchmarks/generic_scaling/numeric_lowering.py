"""Compare numeric LLVM values with arena lowering on one matched native engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from benchmarks.generic_scaling.validate import load_runtime


def main() -> None:
    """Compile outside timing and validate complete outputs against arena lowering."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--write-references", action="store_true")
    parser.add_argument("--limit", type=int, choices=[0, 4, 8, 16], required=True)
    parser.add_argument("--bases", nargs="+", default=["Pauli", "Majorana", "Dirac", "Weyl"])
    parser.add_argument("--count", type=int, default=262144)
    parser.add_argument("--gates", type=int, default=129)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--general", action="store_true")
    profiling = parser.add_mutually_exclusive_group()
    profiling.add_argument("--telemetry", action="store_true")
    profiling.add_argument("--hardware", action="store_true")
    parser.add_argument("--allow-development-host", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.gates < 2:
        parser.error("at least one repetition and two gates are required")
    load_runtime(args.runtime)

    # The selected native ABI must be loaded before these modules bind it.
    from benchmarks.engine_rates.run import BASES, circuit, metadata
    from benchmarks.generic_scaling.run import load_native, normalized_terms
    from propaq import Parameter
    from propaq.compiler.codegen.lowering import _LLVMProgramLowerer
    from propaq.propagators._backend import words

    machine = metadata()
    if not args.allow_development_host and (
        not machine["host"].startswith("amr-") or machine["physical_cores"] != 64
    ):
        parser.error("the benchmark requires 64 physical AMR cores")
    if not 1 <= args.workers <= machine["physical_cores"]:
        parser.error("worker count exceeds the allocation")
    native = load_native(args.native.resolve())
    base = Path(__file__).resolve().parent
    args.references.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "metadata": machine,
                    "arguments": vars(args),
                    "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
                    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                },
                default=str,
            )
            + "\n"
        )
        output.flush()
        for name in args.bases:
            basis = BASES[name]
            with np.load(base / "references" / f"{name}-{args.count}-closed-False.npz") as stored:
                inputs = list(zip(stored["keys"].tolist(), stored["values"].tolist(), strict=True))
            module = basis.compile()
            started = time.perf_counter()
            lowerer = _LLVMProgramLowerer(
                module.algebra,
                basis,
                128 // basis.bits_per_unit(),
                clifford_frame=False,
                numeric_expansion_limit=args.limit,
            )
            program = lowerer.build()
            compile_seconds = time.perf_counter() - started
            operations = []
            for layer in reversed(circuit(basis, 128, args.gates).layers):
                for gate in reversed(layer):
                    if isinstance(gate.angle, Parameter):
                        raise ValueError("numeric benchmarks require bound angles")
                    operations.append((words(gate.generator), float(gate.angle)))
            work = native.Workload(
                program,
                inputs,
                operations,
                {"workers": args.workers, "pin": True, "general": args.general},
            )
            warm = work.run()
            if args.telemetry:
                measured = [work.probe() for _ in range(args.repeats)]
                if not all(row["telemetry_enabled"] for row in measured):
                    raise RuntimeError("telemetry requires the instrumented native library")
                samples = [row["scope_seconds"] for row in measured]
            else:
                measured = []
                samples = [work.run()["seconds"] for _ in range(args.repeats)]
            hardware = []
            if args.hardware:
                from benchmarks.generic_scaling.cpu_profile import attached_perf, counter_rows

                folder = base / "cpu-artifacts" / args.output.stem / name
                folder.mkdir(parents=True, exist_ok=True)
                for category, events in (
                    ("core", "{cycles:u,instructions:u}"),
                    ("cache", "{cycles:u,instructions:u,cache-misses:u}"),
                ):
                    for repeat in range(args.repeats):
                        with attached_perf(
                            "stat", events, folder / f"{category}-{repeat}", os.getpid()
                        ) as (fd, path):
                            measurement = work.probe(control_fd=fd)
                        counters = counter_rows(path)
                        if not counters or any(
                            row["value"] is None or row["coverage_percent"] != 100
                            for row in counters
                        ):
                            raise RuntimeError("hardware counts are missing or multiplexed")
                        hardware.append(
                            {"category": category, "measurement": measurement, "counters": counters}
                        )
            actual = normalized_terms(work.run(terms=True)["terms"])
            path = args.references / f"{name}-{args.count}-{args.gates}-{args.general}.npz"
            if not path.exists():
                if not args.write_references or args.limit != 0:
                    raise FileNotFoundError(path)
                np.savez_compressed(path, keys=actual[0], values=actual[1])
            with np.load(path) as expected:
                np.testing.assert_array_equal(actual[0], expected["keys"])
                np.testing.assert_allclose(actual[1], expected["values"], atol=1e-9, rtol=1e-9)
                maximum_error = float(np.max(np.abs(actual[1] - expected["values"])))
            row = {
                "basis": name,
                "limit": args.limit,
                "effective_limit": lowerer.numeric_expansion_limit,
                "terms": len(inputs),
                "gates": args.gates,
                "workers": args.workers,
                "samples": samples,
                "median_seconds": statistics.median(samples),
                "counts": warm["counts"],
                "maximum_error": maximum_error,
                "compile_seconds": compile_seconds,
                "llvm_ir_bytes": len(program.module_ir.encode()),
                "numeric_helpers": sorted(lowerer.numeric_functions),
                "fingerprint": program.fingerprint,
                "source_hash": program.source_hash,
                "telemetry": measured,
                "hardware": hardware,
            }
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(name, args.limit, row["median_seconds"], maximum_error, flush=True)
            del work


if __name__ == "__main__":
    main()
