"""Checkpoint full interacting Hubbard attempts at safe gate boundaries."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import resource
import signal
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.dirac_paper.model import TwoPerSpeciesDirac, interacting_step
from benchmarks.dirac_paper.sector import SectorTrotter
from benchmarks.engine_rates.run import metadata
from propaq import Circuit, CoefficientTruncator, Expansion, _rust_core
from propaq.propagators._backend import lower_circuit, to_backend


@dataclass(frozen=True)
class TrajectoryConfig:
    """Physical parameters and the numerical policy that a resume must retain."""

    rows: int = 6
    columns: int = 6
    interaction: float = 8.0
    cutoff: float = 1e-3
    dt: float = 0.1
    steps: int = 120
    workers: int = 64
    chunk_gates: int = 12

    def __post_init__(self) -> None:
        if (
            min(self.rows, self.columns) < 2
            or min(self.steps, self.workers, self.chunk_gates) < 1
            or not all(math.isfinite(value) for value in (self.interaction, self.cutoff, self.dt))
            or self.cutoff < 0
            or self.dt <= 0
        ):
            raise ValueError("invalid trajectory configuration")


def atomic_json(path: Path, value: object) -> None:
    """Commit a complete JSON document without exposing a partial rewrite."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def commit(
    root: Path,
    terms: Any,
    state: dict[str, Any],
    previous: dict[str, Any] | None,
    *,
    save_operators: bool = True,
) -> None:
    """Save scalar progress or commit a resumable operator and its manifest."""
    if not save_operators:
        state.pop("operator", None)
        atomic_json(root / "progress.json", state)
        return
    filename = f"operator-{state['generation']:06d}.bin"
    temporary = root / (filename + ".tmp")
    terms.save(str(temporary))
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, root / filename)
    state["operator"] = filename
    if previous is not None:
        atomic_json(root / "previous.json", previous)
    atomic_json(root / "checkpoint.json", state)
    (root / "progress.json").unlink(missing_ok=True)
    retained = {filename, previous["operator"] if previous is not None else filename}
    for old in root.glob("operator-*.bin"):
        if old.name not in retained:
            old.unlink()


def reference_curve(config: TrajectoryConfig, root: Path) -> list[float]:
    """Cache the full fixed-spin Trotter curve independently of operator truncation."""
    path = root / "reference.json"
    physical = {
        key: value
        for key, value in asdict(config).items()
        if key not in {"cutoff", "workers", "chunk_gates"}
    }
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["config"] != physical:
            raise ValueError("reference parameters differ from the trajectory")
        return list(saved["doublons"])
    clock = time.perf_counter()
    reference = SectorTrotter.from_lattice(
        config.rows, config.columns, config.interaction, config.dt
    )
    values = [2.0]
    for step in range(config.steps):
        values.append(reference.advance())
        if (step + 1) % 20 == 0:
            print(
                json.dumps(
                    {
                        "event": "reference",
                        "step": step + 1,
                        "elapsed_s": time.perf_counter() - clock,
                    }
                ),
                flush=True,
            )
    atomic_json(
        path,
        {
            "config": physical,
            "doublons": values,
            "dimension": int(reference.state.size),
            "build_s": time.perf_counter() - clock,
        },
    )
    return values


def attempt(
    root: Path,
    config: TrajectoryConfig,
    *,
    resume: bool = False,
    max_seconds: float = 780,
    max_rss_gib: float = 48,
    stop_requested: Callable[[], bool] = lambda: False,
    save_operators: bool = True,
    resume_runner_sha256: str | None = None,
) -> dict[str, Any]:
    """Continue toward every requested time point until completion or a resource stop."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "attempt.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _attempt_locked(
            root,
            config,
            resume,
            max_seconds,
            max_rss_gib,
            stop_requested,
            save_operators,
            resume_runner_sha256,
        )


def _attempt_locked(
    root: Path,
    config: TrajectoryConfig,
    resume: bool,
    max_seconds: float,
    max_rss_gib: float,
    stop_requested: Callable[[], bool],
    save_operators: bool,
    resume_runner_sha256: str | None,
) -> dict[str, Any]:
    start = time.perf_counter()
    if (
        not math.isfinite(max_seconds)
        or not math.isfinite(max_rss_gib)
        or max_seconds < 0
        or max_rss_gib <= 0
    ):
        raise ValueError("invalid resource limits")
    machine = metadata()
    for filename in ("trajectory.py", "sector.py", "model.py"):
        machine[filename + "_sha256"] = hashlib.sha256(
            Path(__file__).with_name(filename).read_bytes()
        ).hexdigest()
    if config.workers > machine["physical_cores"]:
        raise ValueError("worker count exceeds physical cores")
    basis = TwoPerSpeciesDirac
    sites, modes = config.rows * config.columns, 2 * config.rows * config.columns
    module = basis.compile()
    program = module.program(modes)
    policy = CoefficientTruncator(config.cutoff)
    runner = _rust_core.RuntimePropagator(
        truncation=policy, n_threads=config.workers, pin_threads=False
    )
    runner._set_compiled_basis(module.descriptor(modes))
    step_circuit, _ = interacting_step(
        basis, config.rows, config.columns, config.interaction, config.dt
    )
    # The engine applies gates in reverse circuit order in the Heisenberg picture.
    ordered = [gate for layer in step_circuit.layers for gate in layer][::-1]
    empty = lower_circuit(Circuit([]), basis, module, modes)
    initial_state = 3 | (3 << sites)
    checkpoint = root / "checkpoint.json"
    state: dict[str, Any]
    if checkpoint.exists():
        if not resume:
            raise FileExistsError("checkpoint exists. Use resume to continue it")
        state = json.loads(checkpoint.read_text())
        if state["config"] != asdict(config) or state["source_hash"] != program.source_hash:
            raise ValueError("checkpoint physical policy or basis source differs")
        if state["metadata"]["native_sha256"] != machine["native_sha256"]:
            raise ValueError("checkpoint native binary differs")
        if any(
            state["metadata"][filename + "_sha256"] != machine[filename + "_sha256"]
            for filename in ("sector.py", "model.py")
        ):
            raise ValueError("checkpoint trajectory or reference source differs")
        saved_runner = state["metadata"]["trajectory.py_sha256"]
        if saved_runner != machine["trajectory.py_sha256"] and saved_runner != resume_runner_sha256:
            raise ValueError("checkpoint runner differs. Pin its reviewed SHA256 to migrate it")
        filename = state["operator"]
        if Path(filename).name != filename or not filename.startswith("operator-"):
            raise ValueError("invalid checkpoint operator path")
        terms = _rust_core.RuntimeTermSum.from_file(
            str(root / filename),
            bits_per_unit=2,
            file_identity=program.file_identity,
            source_hash=program.source_hash,
            kind=program.kind,
        )
    else:
        if (root / "progress.json").exists():
            raise FileExistsError("scalar progress exists but has no resumable operator")
        observable = Expansion(
            {
                basis(3 << (2 * site) | 3 << (2 * (site + sites)), n_units=modes): 1.0
                for site in range(sites)
            },
            basis=basis,
            n_units=modes,
        )
        terms = to_backend(observable, module, dtype="complex128")
        state = {
            "schema": 1,
            "config": asdict(config),
            "metadata": machine,
            "source_hash": program.source_hash,
            "fingerprint": program.fingerprint,
            "generation": 0,
            "step": 0,
            "gate_offset": 0,
            "gates_per_step": len(ordered),
            "status": "running",
            "records": [
                {
                    "step": 0,
                    "time": 0.0,
                    "doublons": 2.0,
                    "terms": len(terms),
                    "reference": 2.0,
                    "absolute_error": 0.0,
                }
            ],
            "events": [],
        }
        commit(root, terms, state, None, save_operators=save_operators)
    state["execution_metadata"] = machine
    state["save_operators"] = save_operators
    state["resumed_checkpoint_generation"] = state["generation"] if resume else None
    progress = checkpoint if save_operators else root / "progress.json"
    if not save_operators:
        state.pop("operator", None)
    reference = reference_curve(config, root)
    state["status"] = "running"
    if not save_operators:
        atomic_json(progress, state)
    try:
        while state["step"] < config.steps:
            elapsed = time.perf_counter() - start
            rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
            reason = (
                "signal"
                if stop_requested()
                else "time_limit"
                if elapsed >= max_seconds
                else "memory_limit"
                if rss_gib >= max_rss_gib
                else None
            )
            if reason is not None:
                state["status"] = reason
                atomic_json(progress, state)
                return state
            previous = json.loads(checkpoint.read_text()) if save_operators else None
            offset = state["gate_offset"]
            end = min(len(ordered), offset + config.chunk_gates)
            chunk = lower_circuit(Circuit(ordered[offset:end][::-1]), basis, module, modes)
            clock = time.perf_counter()
            terms = runner.propagate(terms, chunk, filename=None)
            propagation_s = time.perf_counter() - clock
            state["generation"] += 1
            state["gate_offset"] = end
            event = {
                "generation": state["generation"],
                "step_in_progress": state["step"] + 1,
                "gates_done": end,
                "terms": len(terms),
                "propagation_s": propagation_s,
                "elapsed_s": time.perf_counter() - start,
                "rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
            }
            if end == len(ordered):
                state["step"] += 1
                state["gate_offset"] = 0
                # Read every retained coefficient without applying a fresh coefficient cut.
                runner.set_truncation(None)
                try:
                    value = runner.expectation_value(
                        terms, empty, initial_state=initial_state, filename=None
                    ).expectation_value
                finally:
                    runner.set_truncation(policy)
                if not math.isfinite(value):
                    raise ValueError("nonfinite checkpoint expectation")
                state["records"].append(
                    {
                        "step": state["step"],
                        "time": config.dt * state["step"],
                        "doublons": value,
                        "terms": len(terms),
                        "reference": reference[state["step"]],
                        "absolute_error": abs(value - reference[state["step"]]),
                    }
                )
                if state["step"] == config.steps:
                    state["status"] = "completed"
            state["events"].append(event)
            clock = time.perf_counter()
            commit(root, terms, state, previous, save_operators=save_operators)
            print(
                json.dumps(
                    {
                        "event": "checkpoint" if save_operators else "progress",
                        **event,
                        "checkpoint_s": time.perf_counter() - clock,
                        "last_complete_time": state["records"][-1]["time"],
                    }
                ),
                flush=True,
            )
    except Exception as error:
        # Preserve the last committed operator and report the failed boundary.
        atomic_json(
            root / "failure.json",
            {
                "type": type(error).__name__,
                "message": str(error),
                "last_committed_generation": json.loads(progress.read_text())["generation"],
            },
        )
        raise
    return state


def main() -> None:
    """Run or resume an attempt with signal-aware checkpoint boundaries."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interaction", type=float, required=True)
    parser.add_argument("--cutoff", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--chunk-gates", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=780)
    parser.add_argument("--max-rss-gib", type=float, default=48)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-operator-checkpoints", action="store_true")
    parser.add_argument("--resume-runner-sha256")
    parser.add_argument("--require-amr", action="store_true")
    args = parser.parse_args()
    machine = metadata()
    if args.require_amr and (
        not machine["host"].startswith("amr-") or machine["physical_cores"] != 64
    ):
        raise RuntimeError("full trajectory requires 64 physical AMR cores")
    requested = False

    def stop(signum: int, frame: object) -> None:
        nonlocal requested
        requested = True

    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    config = TrajectoryConfig(
        interaction=args.interaction,
        cutoff=args.cutoff,
        workers=args.workers,
        chunk_gates=args.chunk_gates,
    )
    result = attempt(
        args.output,
        config,
        resume=args.resume,
        max_seconds=args.max_seconds,
        max_rss_gib=args.max_rss_gib,
        stop_requested=lambda: requested,
        save_operators=not args.no_operator_checkpoints,
        resume_runner_sha256=args.resume_runner_sha256,
    )
    print(
        json.dumps(
            {
                "event": "finished",
                "status": result["status"],
                "last_complete_time": result["records"][-1]["time"],
                "gate_offset": result["gate_offset"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
