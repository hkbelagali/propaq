"""Measure generic-engine scaling with retained LLVM programs and native inputs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import resource
import statistics
import time
from pathlib import Path

import numpy as np

from benchmarks.engine_rates.run import BASES, circuit, metadata, observable
from propaq import Expansion, Parameter, Propagator
from propaq.compiler.codegen.abi import RUNTIME_ABI_VERSION
from propaq.propagators._backend import words


def load_native(path: Path):
    """Load one frozen core build in this process."""
    spec = importlib.util.spec_from_file_location("_engine_scaling", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load benchmark adapter from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    query = getattr(module, "compiled_runtime_abi", None)
    if query is None or tuple(query()) != RUNTIME_ABI_VERSION:
        raise RuntimeError("benchmark adapter and compiler ABI differ; rebuild the native adapter")
    return module


def normalized_terms(terms: list) -> tuple[np.ndarray, np.ndarray]:
    """Order physical output terms independently of partition and row order."""
    ordered = sorted(terms, key=lambda entry: tuple(reversed(entry[0])))
    return np.asarray([key for key, _ in ordered], dtype=np.uint64), np.asarray(
        [value for _, value in ordered], dtype=np.complex128
    )


def main() -> None:
    """Append warmed samples and verify full output vectors outside timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--inputs-from", type=Path)
    parser.add_argument("--write-references", action="store_true")
    parser.add_argument("--bases", nargs="+", default=["Pauli", "Majorana", "Dirac", "Weyl"])
    parser.add_argument("--counts", type=int, nargs="+", default=[32768, 262144])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 8, 64])
    parser.add_argument("--gates", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--case", choices=["closed", "growth", "cutoff"], default="closed")
    parser.add_argument("--general", action="store_true")
    parser.add_argument("--unpinned", action="store_true")
    parser.add_argument("--public-check", action="store_true")
    parser.add_argument("--require-amr", action="store_true")
    args = parser.parse_args()
    native = load_native(args.native.resolve())
    machine = metadata()
    machine["core_sha256"] = hashlib.sha256(args.native.read_bytes()).hexdigest()
    machine["core_path"] = str(args.native)
    machine["scaling_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.require_amr and (
        not machine["host"].startswith("amr-") or machine["physical_cores"] != 64
    ):
        raise RuntimeError("this campaign requires 64 physical AMR cores")
    if min(args.workers) < 1 or max(args.workers) > machine["physical_cores"]:
        raise ValueError("worker counts exceed the allocation")
    args.references.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"metadata": machine, "arguments": vars(args)}, default=str) + "\n")
        output.flush()
        for count in args.counts:
            for name in args.bases:
                basis = BASES[name]
                obs = None
                if args.inputs_from is not None:
                    if args.case == "growth":
                        raise ValueError("growth uses the original projected input")
                    path = args.inputs_from / f"{name}-{count}-closed-False.npz"
                    with np.load(path) as stored:
                        inputs = list(
                            zip(stored["keys"].tolist(), stored["values"].tolist(), strict=True)
                        )
                else:
                    obs = observable(basis, count, 128)
                if args.case == "growth":
                    if obs is None:
                        raise ValueError("growth requires an original observable")
                    projected = Expansion(
                        {term: value for term, value in obs.items() if term.bits.value & 15 < 8}
                    )
                    obs = 0.5 * (projected + projected.adjoint())
                gates = circuit(basis, 128, args.gates)
                n_units = 128 // basis.bits_per_unit()
                program = basis.compile().program(n_units)
                if obs is not None:
                    inputs = [(words(term), value) for term, value in obs.items()]
                operations = []
                for layer in reversed(gates.layers):
                    for gate in reversed(layer):
                        if isinstance(gate.angle, Parameter):
                            raise ValueError("numerical benchmarks require bound angles")
                        operations.append((words(gate.generator), float(gate.angle)))
                reference_file = args.references / f"{name}-{count}-{args.case}-{args.general}.npz"
                reference = None
                if reference_file.exists():
                    with np.load(reference_file) as stored:
                        reference = (stored["keys"], stored["values"])
                for workers in args.workers:
                    options = {
                        "workers": workers,
                        "pin": not args.unpinned,
                        "general": args.general,
                        "min_coeff": 0.1 if args.case == "cutoff" else None,
                    }
                    work = native.Workload(program, inputs, operations, options)
                    warm = work.run()
                    samples, cpu_samples, switches, diagnostics = [], [], [], []
                    for _ in range(args.repeats):
                        usage = resource.getrusage(resource.RUSAGE_SELF)
                        cpu = time.process_time()
                        result = work.run()
                        cpu_samples.append(time.process_time() - cpu)
                        after = resource.getrusage(resource.RUSAGE_SELF)
                        switches.append(
                            after.ru_nvcsw + after.ru_nivcsw - usage.ru_nvcsw - usage.ru_nivcsw
                        )
                        if result["counts"] != warm["counts"] or not np.isclose(
                            result["expectation"], warm["expectation"], atol=1e-8, rtol=1e-9
                        ):
                            raise AssertionError("repeated runs changed propagation")
                        samples.append(result["seconds"])
                        diagnostics.append(
                            {
                                key: result[key]
                                for key in ("scan", "absorb", "claims", "scan_busy", "absorb_busy")
                            }
                        )
                    checked = work.run(terms=True)
                    keys, values = normalized_terms(checked["terms"])
                    if reference is None:
                        if not args.write_references:
                            raise FileNotFoundError(reference_file)
                        np.savez_compressed(reference_file, keys=keys, values=values)
                        reference = keys, values
                    np.testing.assert_array_equal(keys, reference[0])
                    np.testing.assert_allclose(values, reference[1], atol=1e-9, rtol=1e-9)
                    if args.public_check and workers == min(args.workers) and args.case == "closed":
                        if obs is None:
                            obs = Expansion(
                                {
                                    basis(
                                        sum(word << (64 * index) for index, word in enumerate(key)),
                                        n_units=n_units,
                                    ): value
                                    for key, value in inputs
                                }
                            )
                        public = Propagator(basis=basis, n_threads=workers, dtype="complex128")
                        public_terms = [
                            (words(term), value)
                            for term, value in public.propagate(obs, gates).items()
                        ]
                        public_keys, public_values = normalized_terms(public_terms)
                        np.testing.assert_array_equal(keys, public_keys)
                        np.testing.assert_allclose(values, public_values, atol=1e-9, rtol=1e-9)
                        del public
                    row = {
                        "basis": name,
                        "count": count,
                        "initial_terms": len(inputs),
                        "workers": workers,
                        "case": args.case,
                        "general": args.general,
                        "pinned": not args.unpinned,
                        "gates": args.gates,
                        "samples": samples,
                        "median": statistics.median(samples),
                        "cpu_samples": cpu_samples,
                        "context_switches": switches,
                        "diagnostics": diagnostics,
                        "counts": warm["counts"],
                        "visited": warm["visited"],
                        "emitted": warm["emitted"],
                        "hits": warm["hits"],
                        "max_error": float(np.max(np.abs(values - reference[1]))),
                        "program": program.fingerprint,
                    }
                    output.write(json.dumps(row) + "\n")
                    output.flush()
                    print(f"{name} {count} {workers} {statistics.median(samples):.6f}s", flush=True)
                    del work
                    gc.collect()


if __name__ == "__main__":
    main()
