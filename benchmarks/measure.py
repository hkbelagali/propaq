"""
Time a call and write the JSON record of a benchmark case.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from workloads import PROBLEMS, Problem

Timed = tuple[Callable[[], Any], Callable[[Any], dict[str, Any]]]
"""
The timed call, and a function that gets the reported fields from its result.
"""


def parser(description: str | None) -> argparse.ArgumentParser:
    """
    Return a parser with the arguments that all Python runners share.
    """
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--case", required=True, help="name of the case in the record")
    result.add_argument("--problem", choices=PROBLEMS, required=True)
    result.add_argument("--steps", type=int, required=True)
    result.add_argument("--cutoff", type=float)
    result.add_argument("--threads", type=int, default=64)
    result.add_argument("--repeats", type=int, default=5, help="largest number of timed calls")
    result.add_argument(
        "--budget", type=float, default=60.0, help="stop the repeats after this time"
    )
    result.add_argument("--single", action="store_true", help="time only the first call")
    result.add_argument("--output", type=Path, required=True)
    return result


def cpu_model() -> str:
    """
    Return the CPU name that Linux reports.
    """
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def measure(
    args: argparse.Namespace,
    prepare: Callable[[argparse.Namespace, Problem], Timed],
    identity: dict[str, Any],
) -> None:
    """
    Run one case and append its record to the output file.

    The first call is a separate field, because it can include compilation. The other calls
    stop at the largest number of repeats or at the time budget. With `--single`, the first
    call is the only call and also the result.

    Args:
        args: The parsed command line.
        prepare: Builds the timed call. Its time is the setup time.
        identity: The name and version of the package.
    """
    problem = PROBLEMS[args.problem](args.steps)
    started = time.perf_counter()
    call, describe = prepare(args, problem)
    setup = time.perf_counter() - started
    started = time.perf_counter()
    result = call()
    first = time.perf_counter() - started
    seconds: list[float] = [first] if args.single else []
    while not args.single and (
        not seconds or (len(seconds) < args.repeats and first + sum(seconds) < args.budget)
    ):
        started = time.perf_counter()
        result = call()
        seconds.append(time.perf_counter() - started)
    options = {k: v for k, v in vars(args).items() if k not in ("output", "repeats", "budget")}
    record = {
        **identity,
        **options,
        "params": problem.params,
        "gates": len(problem.gates),
        "setup_seconds": setup,
        "first_seconds": first,
        "seconds": seconds,
        **describe(result),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "cpu": cpu_model(),
        "host": platform.node(),
        "job": os.environ.get("SLURM_JOB_ID"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record) + "\n")
    keys = ("package", "version", "case", "steps", "threads", "first_seconds", "seconds")
    print(" ".join(f"{k}={record.get(k)}" for k in (*keys, "final_terms", "value")), flush=True)
