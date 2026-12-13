"""Compare real actions with validated replay through the same native engine."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from benchmarks.engine_rates.replay import (
    ReplayKernel,
    ReplayTable,
    compile_replay,
    key_integer,
    signature_index,
)
from benchmarks.engine_rates.run import (
    BASES,
    circuit,
    descriptor,
    metadata,
    observable,
    rates,
    summary,
)
from propaq import Logger, _rust_core
from propaq.basis import Basis
from propaq.compiler.codegen.llvm import CompiledBatch
from propaq.compiler.codegen.lowering import CompiledProgram
from propaq.propagators._backend import lower_circuit, to_backend, words

WORK_FIELDS = (
    "visited",
    "emitted",
    "declined",
    "exchange_hits",
    "terms",
    "overflow_rows",
    "inline_positions",
)


def require_agreement(reference: Any, result: Any) -> None:
    """Reject changed term counts or expectation values before accepting clocks."""
    if list(reference.n_terms) != list(result.n_terms) or not math.isclose(
        reference.expectation_value, result.expectation_value, rel_tol=1e-10, abs_tol=1e-9
    ):
        raise AssertionError("replay changed numerical propagation")


def capture_table(runner: Any, keys: list[list[int]], gates: Any) -> ReplayTable:
    """Capture each distinct numeric gate across the entire closed input domain."""
    flat = [word for key in keys for word in key]
    distinct: dict[int, float] = {}
    captures = []
    for layer in gates.layers:
        for gate in layer:
            generator = words(gate.generator)
            key = key_integer(generator)
            theta = float(gate.angle)
            if complex(gate.generator_phase) != 1:
                raise ValueError("replay requires unit generator phase")
            if key in distinct:
                if distinct[key] != theta:
                    raise ValueError("replay requires one angle for each generator")
                continue
            distinct[key] = theta
            captures.append(runner._capture_action(flat, generator, theta))
    return ReplayTable.from_captures(keys, tuple(distinct), tuple(distinct.values()), captures)


def validate_replay(runner: Any, keys: list[list[int]], table: ReplayTable, spec: Any) -> None:
    """Compare every replay branch with the captured ordered native branches."""
    runner._set_compiled_basis(spec)
    flat = [word for key in keys for word in key]
    for gate, (generator, theta) in enumerate(zip(table.generators, table.angles, strict=True)):
        captured = runner._capture_action(flat, [generator] + [0] * (table.word_count - 1), theta)
        rows: list[list[tuple[int, complex]]] = [[] for _ in keys]
        for row, child, factor in captured:
            rows[row].append((key_integer(keys[row]) ^ key_integer(child), factor))
        for key, row in zip(keys, rows, strict=True):
            if tuple(row) != table.signatures[64 * gate + signature_index(key_integer(key))]:
                raise AssertionError("replay changed an ordered native action branch")


def validate_fixed(keys: list[list[int]], replay: ReplayKernel, program: CompiledProgram) -> None:
    """Check every fixed-output branch against the captured signature."""
    table = replay.table
    batch = CompiledBatch(
        replay.jit.engine.get_function_address("replay_fixed"),
        table.word_count,
        table.max_branches,
        program.n_units,
        replay.module_ir,
        (replay, program),
        program.bits_per_unit,
    )
    for gate, (generator, theta) in enumerate(zip(table.generators, table.angles, strict=True)):
        destinations, factors, counts = batch.run(keys, generator, theta)
        for source, children, coefficients, count in zip(
            keys, destinations, factors, counts, strict=True
        ):
            row = tuple(
                (key_integer(source) ^ key_integer(child), complex(*factor))
                for child, factor in zip(children[:count], coefficients[:count], strict=True)
            )
            if row != table.signatures[64 * gate + signature_index(key_integer(source))]:
                raise AssertionError("fixed replay changed an ordered native action branch")


def run_case(
    basis: type[Basis],
    *,
    count: int,
    bits: int,
    workers: int,
    repeats: int,
    reverse: bool,
    logs: Path,
) -> list[dict[str, Any]]:
    """Reuse one worker pool while interleaving real, arena and fixed actions."""
    obs = observable(basis, count, bits)
    gates = circuit(basis, bits, 8)
    n = obs.n_units
    if n is None:
        raise ValueError("benchmark observable needs a system size")
    module = basis.compile()
    program = module.program(n)
    native_terms = to_backend(obs, module, dtype="complex128")
    native_gates = lower_circuit(gates, basis, module, n)
    keys = [words(term) for term in obs.terms]
    state = (1 << (n * basis.state_bits_per_unit())) - 1
    runner = _rust_core.RuntimePropagator(n_threads=workers)
    runner._set_compiled_basis(descriptor(module, n, True))
    start = time.perf_counter()
    table = capture_table(runner, keys, gates)
    replay = compile_replay(table)
    capture_seconds = time.perf_counter() - start
    arena_spec = replay.descriptor(program, "arena", False)
    validate_replay(runner, keys, table, arena_spec)
    validate_fixed(keys, replay, program)
    modes = ["auto", "general"] if basis.__name__ in {"Pauli", "Majorana"} else ["auto"]
    records = []
    for path in reversed(modes) if reverse else modes:
        folded = path == "auto"
        specs = {
            "real": descriptor(module, n, path == "general"),
            "arena": replay.descriptor(program, "arena", folded),
            "fixed": replay.descriptor(program, "fixed", folded),
        }
        wall: dict[str, list[float]] = {name: [] for name in specs}
        cpu: dict[str, list[float]] = {name: [] for name in specs}
        reference = None
        for spec in specs.values():
            runner._set_compiled_basis(spec)
            result = runner.expectation_value(
                native_terms, native_gates, initial_state=state, filename=None
            )
            if reference is None:
                reference = result
            else:
                require_agreement(reference, result)
        for repeat in range(repeats):
            order = list(specs)
            if bool(repeat % 2) != reverse:
                order.reverse()
            for variant in order:
                runner._set_compiled_basis(specs[variant])
                start, process_start = time.perf_counter(), time.process_time()
                result = runner.expectation_value(
                    native_terms, native_gates, initial_state=state, filename=None
                )
                cpu[variant].append(time.process_time() - process_start)
                wall[variant].append(time.perf_counter() - start)
                require_agreement(reference, result)
        phases = {}
        gate_work = {}
        # Diagnostics run outside all timed samples and use a separate logger.
        for variant, spec in specs.items():
            logfile = logs / f"{basis.__name__}-{path}-{variant}.jsonl"
            diagnostic = _rust_core.RuntimePropagator(
                n_threads=workers, logger=Logger(str(logfile))
            )
            diagnostic._set_compiled_basis(spec)
            result = diagnostic.expectation_value(
                native_terms, native_gates, initial_state=state, filename=None
            )
            require_agreement(reference, result)
            del diagnostic
            events = [json.loads(line) for line in logfile.read_text().splitlines()]
            phases[variant] = next(
                event for event in events if event.get("event") == "engine_phases"
            )
            gate_work[variant] = [
                event["terms_before"] for event in events if event.get("event") == "truncation"
            ]
            if len(gate_work[variant]) != 8:
                raise AssertionError("missing gate work counters")
            if variant != "real" and (
                any(phases[variant][field] != phases["real"][field] for field in WORK_FIELDS)
                or gate_work[variant] != gate_work["real"]
            ):
                raise AssertionError("replay changed physical engine work")
            logical = sum(gate_work[variant])
            records.append(
                {
                    "basis": basis.__name__,
                    "path": path,
                    "variant": variant,
                    "bits": bits,
                    "count": count,
                    "workers": workers,
                    "logical_updates": logical,
                    "term_counts": list(result.n_terms),
                    "expectation": result.expectation_value,
                    "wall_s": summary(wall[variant]),
                    "cpu_s": summary(cpu[variant]),
                    "rates": rates(logical, summary(wall[variant])["median"], workers),
                    "phases": phases[variant],
                    "gate_work": gate_work[variant],
                    "table_digest": table.digest,
                    "captured_rows": table.validated_rows,
                    "max_branches": table.max_branches,
                    "capture_compile_s": capture_seconds,
                    "program_fingerprint": program.fingerprint,
                }
            )
    del runner
    gc.collect()
    return records


def main() -> None:
    """Save recoverable records from one matched-work campaign."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=128, choices=(64, 128, 256))
    parser.add_argument("--count", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--bases", nargs="+", default=["Pauli", "Majorana", "Dirac", "Weyl"], choices=BASES
    )
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--require-amr", action="store_true")
    args = parser.parse_args()
    machine = metadata()
    machine.update(
        {
            "matched_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "replay_sha256": hashlib.sha256(
                Path(__file__).with_name("replay.py").read_bytes()
            ).hexdigest(),
            "reverse": args.reverse,
        }
    )
    if args.require_amr and (
        not machine["host"].startswith("amr-") or machine["physical_cores"] != 64
    ):
        raise RuntimeError("matched campaign requires 64 physical AMR cores")
    if not 1 <= args.workers <= machine["physical_cores"] or args.repeats < 1:
        raise ValueError("invalid workers or repeats")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.with_suffix("")
    logs.mkdir()
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"metadata": machine}) + "\n")
        output.flush()
        for name in reversed(args.bases) if args.reverse else args.bases:
            for record in run_case(
                BASES[name],
                count=args.count,
                bits=args.bits,
                workers=args.workers,
                repeats=args.repeats,
                reverse=args.reverse,
                logs=logs,
            ):
                output.write(json.dumps(record) + "\n")
                output.flush()
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
