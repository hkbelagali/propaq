"""Measure warmed native propagation and general action evaluation."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

from benchmarks.engine_rates.bases import Transfer, Weyl
from propaq import Circuit, Dirac, Logger, Majorana, Pauli, Rotation, _rust_core
from propaq.basis import Basis, Expansion
from propaq.propagators._backend import lower_circuit, to_backend, words

BASES = {b.__name__: b for b in (Pauli, Majorana, Dirac, Weyl, Transfer)}


def summary(samples: list[float]) -> dict[str, Any]:
    """Retain all samples together with their median and range."""
    return {
        "samples": samples,
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
    }


def rates(updates: int, seconds: float, workers: int) -> dict[str, float]:
    """Normalize logical work by worker capacity and propagation wall time."""
    if updates < 0 or seconds <= 0 or workers < 1:
        raise ValueError("work must be nonnegative and time and workers must be positive")
    return {
        "updates_per_second": updates / seconds,
        "updates_per_worker_second": updates / (workers * seconds),
    }


def observable(basis: type[Basis], count: int, bits: int) -> Expansion:
    """Build a Hermitian observable with a closed four-bit active key space."""
    if count < 16 or count % 16 or (count // 16) & (count // 16 - 1):
        raise ValueError("term count must be sixteen times a power of two")
    unit_bits = basis.bits_per_unit()
    n = bits // unit_bits
    spectator_bits = (count // 16 - 1).bit_length()
    first = 1 if basis is Weyl else 2
    if first + spectator_bits >= n:
        raise ValueError("key width is too small for the spectator set")
    label = 8 if basis is Weyl else (2 if basis is Pauli else 3)
    terms: dict[Basis, complex] = {}
    for index in range(count // 16):
        spectator = label << (unit_bits * (n - 1))
        for bit in range(spectator_bits):
            if index & (1 << bit):
                spectator |= label << (unit_bits * (first + bit))
        for local in range(16):
            key = basis(spectator | local, n_units=n)
            coefficient = complex(
                1 + local / 37 + ((index * 7919) % 104729) / 104729,
                0.13 if basis in (Dirac, Weyl) else 0,
            )
            terms[key] = coefficient
    adjoints: dict[Basis, complex] = {}
    for term, coefficient in terms.items():
        for adjoint, phase in Expansion(term.adjoint()).items():
            adjoints[adjoint] = adjoints.get(adjoint, 0j) + coefficient.conjugate() * phase
    if not adjoints.keys() <= terms.keys():
        raise AssertionError("spectator key set is not closed under adjoints")
    hermitian = {
        term: (coefficient + adjoints.get(term, 0j)) * 0.5 for term, coefficient in terms.items()
    }
    return Expansion(hermitian, basis=basis, n_units=n)


def circuit(basis: type[Basis], bits: int, gates: int) -> Circuit:
    """Act only on the closed local key set."""
    generators = (1, 4, 3, 12) if basis is not Weyl else (1, 4, 5, 2)
    return Circuit(
        [
            Rotation(
                basis(generators[g % 4], n_units=bits // basis.bits_per_unit()),
                (0.17, -0.31, 0.23, 0.43)[g % 4],
            )
            for g in range(gates)
        ]
    )


def descriptor(module: Any, n: int, general: bool) -> Any:
    """Retain compiler ownership while disabling optional binary shortcuts."""
    if not general:
        return module.descriptor(n)
    p = module.program(n)
    addresses = dict(p.queries)
    addresses.update(
        action=p.action_address,
        symbolic_action=p.symbolic_action_address,
        fixed_action=None,
        fold=None,
        rotation_sign=None,
    )
    return _rust_core.CompiledBasis(
        basis_name=module.basis.__name__,
        file_identity=module.file_identity,
        source_hash=module.source_hash,
        kind=module.kind,
        n_units=n,
        bits_per_unit=module.bits_per_unit,
        state_bits_per_unit=module.state_bits_per_unit,
        word_count=p.word_count,
        flags=p.flags & ~(512 | 64),
        addresses=addresses,
        owner=p,
        max_fixed_branches=0,
        max_positions_per_weight=p.max_positions_per_weight,
    )


def metadata() -> dict[str, Any]:
    """Record affinity and physical core identities from Linux sysfs."""
    affinity = sorted(os.sched_getaffinity(0))
    physical = set()
    for cpu in affinity:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        physical.add(
            (int((root / "physical_package_id").read_text()), int((root / "core_id").read_text()))
        )
    with Path(_rust_core.__file__).open("rb") as native:
        native_hash = hashlib.file_digest(native, "sha256").hexdigest()
    return {
        "native_sha256": native_hash,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "host": platform.node(),
        "affinity": affinity,
        "physical_cores": len(physical),
        "cpuinfo": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "python": platform.python_version(),
        "slurm_job": os.getenv("SLURM_JOB_ID"),
    }


def measure(
    basis: type[Basis],
    count: int,
    bits: int,
    workers: int,
    general: bool,
    args: argparse.Namespace,
    root: Path,
    prepared: tuple[Any, ...],
) -> dict[str, Any]:
    """Time native inputs and collect phase counters in a separate run."""
    obs, gates, module, native_terms, native_gates = prepared
    spec = descriptor(module, obs.n_units, general)
    state = (1 << (obs.n_units * basis.state_bits_per_unit())) - 1
    runner = _rust_core.RuntimePropagator(n_threads=workers)
    runner._set_compiled_basis(spec)
    warm = runner.expectation_value(native_terms, native_gates, initial_state=state, filename=None)
    wall, cpu = [], []
    for _ in range(args.repeats):
        t, c = time.perf_counter(), time.process_time()
        result = runner.expectation_value(
            native_terms, native_gates, initial_state=state, filename=None
        )
        cpu.append(time.process_time() - c)
        wall.append(time.perf_counter() - t)
        if list(result.n_terms) != list(warm.n_terms) or not math.isclose(
            result.expectation_value, warm.expectation_value, rel_tol=1e-10, abs_tol=1e-9
        ):
            raise AssertionError("repeated propagation changed its result")
    profile_keys = [word for term in obs.terms for word in words(term)]
    action = [
        runner._profile_action(profile_keys, words(gates.layers[0][0].generator), 0.17)
        for _ in range(args.repeats)
    ]
    del runner
    gc.collect()
    tag = f"{basis.__name__}-{count}-{bits}-{workers}-{'general' if general else 'auto'}"
    path = root / f"{tag}.jsonl"
    path.unlink(missing_ok=True)
    runner = _rust_core.RuntimePropagator(n_threads=workers, logger=Logger(str(path)))
    runner._set_compiled_basis(spec)
    diagnostic = runner.expectation_value(
        native_terms, native_gates, initial_state=state, filename=None
    )
    del runner
    events = [json.loads(line) for line in path.read_text().splitlines()]
    phases = next(e for e in events if e.get("event") == "engine_phases")
    before = [e["terms_before"] for e in events if e.get("event") == "truncation"]
    if len(before) != args.gates:
        raise AssertionError(f"missing gate counters in {path}")
    if list(diagnostic.n_terms) != list(warm.n_terms):
        raise AssertionError("logging changed term counts")
    updates = sum(before)
    record = {
        "basis": basis.__name__,
        "program_fingerprint": module.program(obs.n_units).fingerprint,
        "count_requested": count,
        "initial_terms": len(obs.terms),
        "bits": bits,
        "dtype": "complex128",
        "workers": workers,
        "path": "general" if general else "auto",
        "gates": args.gates,
        "wall_s": summary(wall),
        "cpu_s": summary(cpu),
        "logical_updates": updates,
        "rates": rates(updates, statistics.median(wall), workers),
        "action_s": summary([a[0] for a in action]),
        "action_evaluations": action[0][1],
        "action_branches": action[0][2],
        "phases": phases,
        "expectation": warm.expectation_value,
        "term_counts": list(warm.n_terms),
        "sparse_key_bytes": warm.sparse_key_bytes,
    }
    return record


def main() -> None:
    """Run one pool at a time and append recoverable JSON records."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[4096, 32768])
    parser.add_argument("--bits", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 8, 64])
    parser.add_argument("--bases", nargs="+", choices=BASES, default=list(BASES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gates", type=int, default=4)
    parser.add_argument("--require-amr", action="store_true")
    args = parser.parse_args()
    machine = metadata()
    if args.require_amr and (
        not machine["host"].startswith("amr-") or machine["physical_cores"] != 64
    ):
        raise RuntimeError(f"expected 64 physical AMR cores, got {machine}")
    if (
        args.repeats < 1
        or args.gates < 1
        or min(args.workers) < 1
        or max(args.workers) > machine["physical_cores"]
    ):
        raise ValueError("invalid repetitions, gates or worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.parent / (args.output.stem + "-phases")
    logs.mkdir(exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps({"metadata": machine}) + "\n")
        output.flush()
        for bits in args.bits:
            for count in args.counts:
                for name in args.bases:
                    basis = BASES[name]
                    obs = observable(basis, count, bits)
                    gates = circuit(basis, bits, args.gates)
                    module = basis.compile()
                    assert obs.n_units is not None
                    prepared = (
                        obs,
                        gates,
                        module,
                        to_backend(obs, module, dtype="complex128"),
                        lower_circuit(gates, basis, module, obs.n_units),
                    )
                    reference = None
                    for general in [False, True] if name in ("Pauli", "Majorana") else [False]:
                        for workers in args.workers:
                            record = measure(
                                BASES[name], count, bits, workers, general, args, logs, prepared
                            )
                            if reference is not None and (
                                record["term_counts"] != reference["term_counts"]
                                or not math.isclose(
                                    record["expectation"],
                                    reference["expectation"],
                                    rel_tol=1e-9,
                                    abs_tol=1e-8,
                                )
                            ):
                                raise AssertionError(
                                    "worker count or dispatch changed numerical results"
                                )
                            reference = record
                            output.write(json.dumps(record) + "\n")
                            output.flush()
                            print(json.dumps(record), flush=True)
                            gc.collect()


if __name__ == "__main__":
    main()
