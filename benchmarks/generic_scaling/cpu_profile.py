"""Measure warmed native gate execution with hardware counters and sampled stacks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.engine_rates.run import BASES, circuit, metadata
from benchmarks.generic_scaling.run import load_native, normalized_terms
from propaq import Parameter
from propaq.propagators._backend import words


def counter_rows(path: Path) -> list[dict[str, Any]]:
    """Retain raw perf values, running time, and counter scheduling coverage."""
    result: list[dict[str, Any]] = []
    if not path.exists():
        return result
    for row in csv.reader(path.read_text().splitlines(), delimiter=";"):
        if not row or row[0].startswith("#") or len(row) < 3:
            continue
        number = row[0].strip()
        if not number:
            continue
        result.append(
            {
                "event": row[2],
                "value": None if number.startswith("<") else float(number),
                "raw_value": number,
                "unit": row[1],
                "runtime_ns": float(row[3]) if len(row) > 3 and row[3] else None,
                "coverage_percent": float(row[4]) if len(row) > 4 and row[4] else None,
            }
        )
    return result


@contextmanager
def attached_perf(mode: str, event: str, artifact: Path, pid: int) -> Iterator[tuple[int, Path]]:
    """Attach after pool creation and control the exact native window by socket."""
    parent, child = socket.socketpair()
    descriptor = child.fileno()
    output = artifact.with_suffix(".csv" if mode == "stat" else ".data")
    target = (
        ["-a", "-C", ",".join(map(str, sorted(os.sched_getaffinity(0))))]
        if mode == "memory"
        else ["-p", str(pid)]
    )
    command = [
        "perf",
        mode,
        *target,
        "-D",
        "-1",
        "--control",
        f"fd:{descriptor},{descriptor}",
    ]
    if mode == "stat":
        command += ["-x", ";", "--no-big-num", "-e", event]
    elif mode == "record":
        command += [
            "-F",
            "99",
            "-e",
            "cycles:u",
            "--call-graph",
            "dwarf,4096",
            "--no-buildid-cache",
        ]
    else:
        command[1] = "record"
        command += ["-e", "ibs_op//", "-c", "1048576", "-d", "--weight", "-R", "--no-buildid-cache"]
    command += ["-o", str(output)]
    with artifact.with_suffix(".stderr").open("w", encoding="utf-8") as errors:
        process = subprocess.Popen(
            command, pass_fds=[descriptor], stdout=subprocess.DEVNULL, stderr=errors
        )
        child.close()
        try:
            yield parent.fileno(), output
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("perf did not exit after interruption") from None
            finally:
                parent.close()


def event_groups(catalog: str, artifacts: Path) -> list[tuple[str, str]]:
    """Select supported event groups and record every failed capability check."""
    groups = [
        ("branches", ["branches", "branch-misses"]),
        ("cache", ["cache-references", "cache-misses"]),
        ("l1_tlb", ["L1-dcache-load-misses", "dTLB-load-misses"]),
        ("instruction_cache", ["L1-icache-load-misses", "iTLB-load-misses"]),
        ("stalls", ["stalled-cycles-frontend", "stalled-cycles-backend"]),
    ]
    aliases = re.findall(
        r"^\s{2}([a-zA-Z][a-zA-Z0-9_.]+)\s*(?:\[[^\n]*\])?\s*$", catalog, re.MULTILINE
    )
    patterns = {
        "dispatch_stalls": r"dispatch.*stall.*(ldq|stq|load|store)|dispatch_token_stalls.*(load|store|ldq|stq)",
        "frontend": r"no_dispatch.*(no_ops|frontend)|ic_fetch_stall",
        "dram_refills": r"data_cache_refills.*(local_dram|remote_dram)",
        "data_refills": r"data_cache_refills.*(local_cache|remote_cache)",
        "register_stalls": r"dispatch_token_stalls.*(reg_file|phy_reg)",
        "retire_stalls": r"dispatch_token_stalls.*retire",
        "l2": r"l2_cache_req_stat.*(miss|hit)|l2_request_g1.*(rd_blk_l|rd_blk_x)",
    }
    for category, pattern in patterns.items():
        found = sorted({name for name in aliases if re.search(pattern, name, re.IGNORECASE)})[:2]
        if found:
            groups.append((category, found))
    supported = [("core", "{cycles:u,instructions:u}")]
    for name, extras in groups:
        events = (
            "{"
            + ",".join(["cycles:u", "instructions:u", *(event + ":u" for event in extras)])
            + "}"
        )
        output = artifacts / f"capability-{name}.csv"
        check = subprocess.run(
            ["perf", "stat", "-x", ";", "-e", events, "-o", str(output), "--", "true"],
            capture_output=True,
            text=True,
        )
        output.with_suffix(".stderr").write_text(check.stderr, encoding="utf-8")
        rows = counter_rows(output)
        if check.returncode == 0 and rows and all(row["value"] is not None for row in rows):
            supported.append((name, events))
    supported.append(
        ("software", "task-clock,context-switches,cpu-migrations,minor-faults,major-faults")
    )
    return supported


def jit_map(program: Any, artifacts: Path) -> list[dict[str, Any]]:
    """Map generated functions using retained addresses and emitted ELF sizes."""
    mappings = []
    owners = [("general", program.owner[:3])]
    if program.fixed_action is not None:
        owners.append(("fixed", program.fixed_action.owner[:3]))
    for label, (engine, module, target) in owners:
        object_path = artifacts / f"jit-{label}.o"
        object_path.write_bytes(target.emit_object(module))
        symbols = subprocess.check_output(
            ["readelf", "--wide", "--syms", str(object_path)], text=True
        )
        for line in symbols.splitlines():
            fields = line.split()
            if len(fields) != 8 or fields[3] != "FUNC" or fields[6] == "UND":
                continue
            size, name = int(fields[2]), fields[7]
            address = engine.get_function_address(name)
            if address and size:
                mappings.append({"address": address, "size": size, "name": name})
    path = Path("/tmp") / f"perf-{os.getpid()}.map"
    path.write_text(
        "".join(f"{row['address']:x} {row['size']:x} {row['name']}\n" for row in mappings),
        encoding="ascii",
    )
    (artifacts / "jit.map").write_bytes(path.read_bytes())
    return mappings


def prepare(
    native: Any, basis: Any, inputs: list, gates: int, general: bool, workers: int
) -> tuple[Any, Any]:
    """Retain the original LLVM program and production core inputs."""
    sequence = circuit(basis, 128, gates)
    operations = []
    for layer in reversed(sequence.layers):
        for gate in reversed(layer):
            if isinstance(gate.angle, Parameter):
                raise ValueError("numerical measurements require bound angles")
            operations.append((words(gate.generator), float(gate.angle)))
    program = basis.compile().program(128 // basis.bits_per_unit())
    return native.Workload(
        program, inputs, operations, {"workers": workers, "pin": True, "general": general}
    ), program


def main() -> None:
    """Collect separate hardware, stack, and instrumented callback measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument(
        "--inputs", type=Path, default=Path("benchmarks/generic_scaling/references")
    )
    parser.add_argument("--count", type=int, default=262144)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--bases", nargs="+", default=["Pauli", "Majorana", "Dirac", "Weyl"])
    parser.add_argument("--general", action="store_true")
    parser.add_argument("--allow-development-host", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--memory-only", action="store_true")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--min-gates", type=int, default=129)
    args = parser.parse_args()
    machine = metadata()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.repeats < 1:
        parser.error("measurement duration must be positive and repeats must be at least one")
    if args.min_gates < 2 or not 1 <= args.workers <= machine["physical_cores"]:
        parser.error("at least two gates and a worker count within the allocation are required")
    if args.quick and args.memory_only:
        parser.error("quick and memory-only modes cannot be combined")
    if args.no_memory and args.memory_only:
        parser.error("no-memory and memory-only modes cannot be combined")
    if not args.allow_development_host and (
        not machine["host"].startswith("amr-") or machine["physical_cores"] != 64
    ):
        raise RuntimeError("the measurement campaign requires 64 physical AMR cores")
    native, telemetry = load_native(args.native.resolve()), load_native(args.telemetry.resolve())
    args.artifacts.mkdir(parents=True, exist_ok=True)
    catalog = subprocess.check_output(["perf", "list", "--details"], text=True)
    (args.artifacts / "pmu-catalog.log").write_text(catalog, encoding="utf-8")
    groups = event_groups(catalog, args.artifacts)
    if args.categories:
        missing = set(args.categories) - {name for name, _ in groups}
        if missing:
            parser.error(f"unsupported event categories {sorted(missing)}")
        groups = [(name, events) for name, events in groups if name in args.categories]
    if args.quick:
        groups = groups[:1]
    if args.memory_only:
        groups = []
    with args.output.open("x", encoding="utf-8") as output:

        def emit(row: dict[str, Any]) -> None:
            output.write(json.dumps(row, default=str) + "\n")
            output.flush()

        emit(
            {
                "metadata": {**machine, "target_pid": os.getpid()},
                "arguments": vars(args),
                "groups": groups,
                "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
                "telemetry_sha256": hashlib.sha256(args.telemetry.read_bytes()).hexdigest(),
            }
        )
        for name in args.bases:
            basis = BASES[name]
            with np.load(args.inputs / f"{name}-{args.count}-closed-False.npz") as stored:
                inputs = list(zip(stored["keys"].tolist(), stored["values"].tolist(), strict=True))
            work, program = prepare(native, basis, inputs, 129, args.general, args.workers)
            warm = work.probe()
            gates = min(
                8193,
                max(
                    args.min_gates,
                    math.ceil(args.seconds / warm["scope_seconds"] * 128 / 4) * 4 + 1,
                ),
            )
            del work
            work, program = prepare(native, basis, inputs, gates, args.general, args.workers)
            work.run()
            expected = normalized_terms(work.run(terms=True)["terms"])
            folder = args.artifacts / name
            folder.mkdir(exist_ok=True)
            mapping = jit_map(program, folder)
            emit(
                {
                    "basis": name,
                    "kind": "setup",
                    "gates": gates,
                    "inputs": len(inputs),
                    "jit_symbols": mapping,
                }
            )
            hooked = [work.probe() for _ in range(3)]
            plain = [row["scope_seconds"] for row in hooked]
            unhooked = [work.run()["seconds"] for _ in range(3)]
            emit(
                {
                    "basis": name,
                    "kind": "baseline",
                    "gate_seconds": plain,
                    "hooked_run_seconds": [row["seconds"] for row in hooked],
                    "run_seconds": unhooked,
                    "gates": gates,
                }
            )
            for category, events in groups:
                for repeat in range(args.repeats):
                    artifact = folder / f"stat-{category}-{repeat}"
                    measurement = None
                    error = None
                    try:
                        with attached_perf("stat", events, artifact, os.getpid()) as (
                            fd,
                            counter_file,
                        ):
                            measurement = work.probe(control_fd=fd)
                    except RuntimeError as exception:
                        error = str(exception)
                    emit(
                        {
                            "basis": name,
                            "kind": "hardware",
                            "category": category,
                            "repeat": repeat,
                            "measurement": measurement,
                            "counters": counter_rows(artifact.with_suffix(".csv")),
                            "error": error,
                        }
                    )
                    print(name, category, repeat, "ok" if error is None else error, flush=True)
            if not args.quick:
                modes = ("memory",) if args.memory_only else ("record", "memory")
                if args.no_memory:
                    modes = ("record",)
                for mode in modes:
                    artifact = folder / mode
                    error = None
                    measurement = None
                    try:
                        with attached_perf(mode, "", artifact, os.getpid()) as (fd, data):
                            measurement = work.probe(control_fd=fd)
                    except RuntimeError as exception:
                        error = str(exception)
                    emit({"basis": name, "kind": mode, "measurement": measurement, "error": error})
                    if error is None:
                        command = [
                            "perf",
                            "report",
                            "--stdio",
                            "--no-children",
                            "--percent-limit",
                            "0.1",
                            "-i",
                            str(data),
                        ]
                        if mode == "memory":
                            command += [
                                "--mem-mode",
                                "--sort",
                                "mem,symbol",
                                "--pid",
                                str(os.getpid()),
                            ]
                        report = subprocess.run(command, capture_output=True, text=True)
                        artifact.with_suffix(".report").write_text(report.stdout, encoding="utf-8")
                        artifact.with_suffix(".report-error").write_text(
                            report.stderr, encoding="utf-8"
                        )
                        emit(
                            {
                                "basis": name,
                                "kind": "report_status",
                                "mode": mode,
                                "returncode": report.returncode,
                                "stderr": report.stderr,
                            }
                        )
            actual = normalized_terms(work.probe(terms=True)["terms"])
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_allclose(actual[1], expected[1], atol=1e-9, rtol=1e-9)
            del work
            if args.memory_only:
                emit(
                    {
                        "basis": name,
                        "kind": "correctness",
                        "maximum_error": float(np.max(np.abs(actual[1] - expected[1]))),
                    }
                )
                continue
            counted, _ = prepare(telemetry, basis, inputs, gates, args.general, args.workers)
            counted.run()
            for scope in ("gates", "run"):
                measurements = [counted.probe(scope=scope) for _ in range(3)]
                emit(
                    {
                        "basis": name,
                        "kind": "telemetry",
                        "scope": scope,
                        "measurements": measurements,
                        "median_seconds": statistics.median(
                            row["scope_seconds"] for row in measurements
                        ),
                    }
                )
            actual = normalized_terms(counted.probe(terms=True)["terms"])
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_allclose(actual[1], expected[1], atol=1e-9, rtol=1e-9)
            emit(
                {
                    "basis": name,
                    "kind": "correctness",
                    "maximum_error": float(np.max(np.abs(actual[1] - expected[1]))),
                }
            )
            del counted


if __name__ == "__main__":
    main()
