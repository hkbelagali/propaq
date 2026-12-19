"""Compare the frozen Rust compiler with the default LLVM compiler.

Compilation, Python input conversion, and backend warmup are outside the timed
region. Run under the repository's strict memory guard on a pinned CPU set.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from propaq import Circuit, Majorana, Pauli, Propagator, Rotation
from propaq.noise import UniformNoiseModel


def _metadata():
    import llvmlite
    from llvmlite import binding

    cpu = {}
    try:
        first = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
        for line in first.splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() in {"model name", "flags", "Features"}:
                cpu[key.strip()] = value.strip()
    except OSError:
        pass
    try:
        rustc = subprocess.run(["rustc", "-Vv"], capture_output=True, text=True)
        rustc_version = rustc.stdout.strip() if rustc.returncode == 0 else None
    except OSError:
        rustc_version = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "rustc": rustc_version,
        "llvmlite": llvmlite.__version__,
        "llvm": binding.llvm_version_info,
        "llvm_cpu": binding.get_host_cpu_name(),
        "llvm_features": binding.get_host_cpu_features().flatten(),
        "build_settings": {
            key: value
            for key, value in os.environ.items()
            if key in {"RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "PYO3_PYTHON"}
            or key.startswith("CARGO_PROFILE_RELEASE_")
        },
    }


def _case(basis, units, gates, seed):
    rng = np.random.default_rng(seed)
    observable = basis(2, n_units=units)
    n_bits = basis.bits_per_unit() * units
    n_words = (n_bits + 63) // 64
    rotations = []
    for _ in range(gates):
        bits = sum(
            int(rng.bit_generator.random_raw()) << (64 * index) for index in range(n_words)
        ) & ((1 << n_bits) - 1)
        rotations.append(
            Rotation(
                basis(bits or 1, n_units=units),
                float(rng.uniform(-1.0, 1.0)),
            )
        )
    circuit = Circuit(rotations)
    return observable, circuit


def _run_worker(config):
    basis = Pauli if config["basis"] == "pauli" else Majorana
    observable, circuit = _case(basis, config["units"], config["gates"], config["seed"])
    options = {
        "basis": basis,
        "n_threads": config["threads"],
        "pin_threads": False,
    }
    if config.get("noise") is not None:
        options["noise"] = UniformNoiseModel(config["noise"])
    options["batch_size"] = config["batch_size"]
    if config["backend"] == "rust":
        options.pop("batch_size")
    propagator = Propagator(**options)
    _, terms, gates = propagator._inputs(observable, circuit)

    def run_once():
        return propagator.backend.expectation_value(terms, gates, initial_state=0)

    warm = run_once()
    samples = []
    for _ in range(config["repeats"]):
        start = perf_counter()
        result = run_once()
        samples.append(perf_counter() - start)
        if result.n_terms != warm.n_terms or not np.isclose(
            result.expectation_value, warm.expectation_value, rtol=0.0, atol=1e-12
        ):
            raise AssertionError("backend results changed between warmup and timed samples")
    return {
        "backend": config["backend"],
        "samples": samples,
        "expectation_value": warm.expectation_value,
        "n_terms": warm.n_terms,
    }


def _worker_result(config, python=None):
    completed = subprocess.run(
        [
            str(python or sys.executable),
            str(Path(__file__).resolve()),
            "--worker",
            json.dumps(config),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def main() -> None:
    """Run the paired warmed-backend benchmark matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--basis", choices=("pauli", "majorana"), nargs="+", default=["pauli", "majorana"]
    )
    parser.add_argument("--units", type=int, nargs="+", default=[10, 65])
    parser.add_argument("--gates", type=int, nargs="+", default=[22, 28])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 256, 1024])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--noise", type=float, help="uniform damping rate")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-python", type=Path)
    parser.add_argument("--worker", nargs="?", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(_run_worker(json.loads(args.worker))))
        return
    if args.baseline_python is None:
        parser.error("pass --baseline-python for the reference compiler environment")
    if args.noise is not None and not math.isfinite(args.noise):
        parser.error("noise must be finite")
    values = [*args.units, *args.gates, *args.threads, *args.batch_sizes, args.repeats]
    if min([*values, args.rounds]) < 1 or max(args.batch_sizes) > 1024:
        parser.error("workload values must be positive and batch sizes may not exceed 1024")

    rows = []
    for basis_name in args.basis:
        for units in args.units:
            for gates_count in args.gates:
                for threads in args.threads:
                    for batch_size in args.batch_sizes:
                        results = {"rust": [], "llvm": []}
                        for round_index in range(args.rounds):
                            order = ("rust", "llvm") if round_index % 2 == 0 else ("llvm", "rust")
                            for backend_name in order:
                                config = {
                                    "backend": backend_name,
                                    "basis": basis_name,
                                    "units": units,
                                    "gates": gates_count,
                                    "threads": threads,
                                    "batch_size": batch_size,
                                    "repeats": args.repeats,
                                    "seed": args.seed,
                                    "noise": args.noise,
                                }
                                python = args.baseline_python if backend_name == "rust" else None
                                results[backend_name].append(_worker_result(config, python))
                            rust_result = results["rust"][-1]
                            llvm_result = results["llvm"][-1]
                            if rust_result["n_terms"] != llvm_result["n_terms"]:
                                raise AssertionError("Rust and LLVM live term counts differ")
                            if not np.isclose(
                                rust_result["expectation_value"],
                                llvm_result["expectation_value"],
                                rtol=0.0,
                                atol=1e-12,
                            ):
                                raise AssertionError("Rust and LLVM expectations differ")
                        rust_samples = [
                            sample for run in results["rust"] for sample in run["samples"]
                        ]
                        llvm_samples = [
                            sample for run in results["llvm"] for sample in run["samples"]
                        ]
                        rust_result = results["rust"][-1]
                        llvm_result = results["llvm"][-1]
                        rows.append(
                            {
                                "basis": basis_name,
                                "units": units,
                                "gates": gates_count,
                                "threads": threads,
                                "batch_size": batch_size,
                                "noise": args.noise,
                                "rounds": args.rounds,
                                "repeats_per_round": args.repeats,
                                "rust_seconds": statistics.median(rust_samples),
                                "llvm_seconds": statistics.median(llvm_samples),
                                "ratio": statistics.median(llvm_samples)
                                / statistics.median(rust_samples),
                                "rust_samples": rust_samples,
                                "llvm_samples": llvm_samples,
                                "expectation_value": rust_result["expectation_value"],
                                "n_terms": rust_result["n_terms"],
                            }
                        )
                        print(
                            f"{basis_name} units={units} gates={gates_count} "
                            f"threads={threads} batch={batch_size}: "
                            f"LLVM/Rust={rows[-1]['ratio']:.3f}",
                            file=sys.stderr,
                            flush=True,
                        )
    metadata = _metadata()
    metadata["baseline_python"] = str(args.baseline_python.absolute())
    report = json.dumps({"metadata": metadata, "matrix": rows}, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
