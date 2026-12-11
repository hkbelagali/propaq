"""Compare compiled actions with an independently installed native baseline."""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path
from statistics import median


def main():
    """Run guarded workers sequentially and validate their outputs before comparing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_python", type=Path)
    parser.add_argument("candidate_python", type=Path)
    parser.add_argument("--baseline-source", type=Path)
    parser.add_argument("--baseline-ref", help="revision of the installed baseline")
    parser.add_argument("--candidate-source", type=Path)
    parser.add_argument(
        "--baseline-implementation",
        choices=("rotation", "specialized", "action"),
        default="specialized",
        help="implementation measured from the baseline checkout (default: specialized)",
    )
    parser.add_argument(
        "--candidate-implementation",
        choices=("rotation", "specialized", "action"),
        default="action",
        help="implementation measured from the candidate checkout (default: action)",
    )
    parser.add_argument(
        "--basis",
        nargs="+",
        choices=("pauli", "majorana"),
        default=("pauli", "majorana"),
        help="basis cases to include",
    )
    parser.add_argument("--units", nargs="+", type=int, default=[10, 65])
    parser.add_argument("--gates", nargs="+", type=int, default=[22, 28])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--limit-mib", type=int, default=1500)
    parser.add_argument("--clifford-frame", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("actions-comparison"))
    args = parser.parse_args()
    if min(*args.units, *args.gates, *args.threads, args.repeats, args.rounds, args.limit_mib) < 1:
        parser.error("sizes, threads, repetitions, and memory limit must be positive")
    root = Path(__file__).resolve().parents[2]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    artifacts = args.out.parent / (args.out.name + "-runs")
    artifacts.mkdir(exist_ok=True)
    builds = (
        (
            "baseline",
            args.baseline_python.absolute(),
            args.baseline_source,
            args.baseline_implementation,
        ),
        (
            "candidate",
            args.candidate_python.absolute(),
            args.candidate_source,
            args.candidate_implementation,
        ),
    )
    reports = []
    for basis in args.basis:
        for units in args.units:
            for gates in args.gates:
                for threads in args.threads:
                    affinity = sorted(os.sched_getaffinity(0))[:threads]
                    if len(affinity) != threads:
                        parser.error("not enough CPUs in this process's affinity for --threads")
                    samples = {label: [] for label, *_ in builds}
                    peaks = {label: 0 for label, *_ in builds}
                    identities = {}
                    expected = None
                    case = f"{basis}-{units}-{gates}-{threads}"
                    for round_ in range(args.rounds):
                        for label, python, source, implementation in builds[
                            :: 1 if round_ % 2 == 0 else -1
                        ]:
                            name = f"{case}-{round_}-{label}"
                            output = artifacts / (name + ".json")
                            env = dict(os.environ, CARGO_BUILD_JOBS="1", CARGO_INCREMENTAL="0")
                            for variable in (
                                "OPENBLAS_NUM_THREADS",
                                "OMP_NUM_THREADS",
                                "MKL_NUM_THREADS",
                                "NUMBA_NUM_THREADS",
                            ):
                                env[variable] = "1"
                            env.pop("PYTHONPATH", None)
                            if source is not None:
                                env["PYTHONPATH"] = str(source.absolute())
                            command = [
                                str(python),
                                str(root / "scripts/memory_guard.py"),
                                "--limit-mib",
                                str(args.limit_mib),
                                "--",
                                "prlimit",
                                "--as=4294967296",
                                "--",
                                "taskset",
                                "-c",
                                ",".join(map(str, affinity)),
                                str(python),
                                "-P",
                                str(root / "benchmarks/scale/bench_actions.py"),
                                "--basis",
                                basis,
                                "--units",
                                str(units),
                                "--gates",
                                str(gates),
                                "--threads",
                                str(threads),
                                "--repeats",
                                str(args.repeats),
                                "--implementation",
                                implementation,
                                "--out",
                                str(output.absolute()),
                            ]
                            if implementation == "rotation" or (
                                implementation == "action" and args.clifford_frame
                            ):
                                command.append("--clifford-frame")
                            print("START", name, flush=True)
                            result = subprocess.run(
                                command, env=env, capture_output=True, text=True
                            )
                            (artifacts / (name + ".log")).write_text(result.stdout + result.stderr)
                            if result.returncode:
                                raise RuntimeError(f"{name} failed: {result.stderr[-3000:]}")
                            report = json.loads(output.read_text())
                            if expected is None:
                                expected = report
                            if report["n_terms"] != expected["n_terms"] or not math.isclose(
                                report["expectation_value"],
                                expected["expectation_value"],
                                rel_tol=1e-10,
                                abs_tol=1e-12,
                            ):
                                raise AssertionError(f"{name}: propagation differs from baseline")
                            sample_values = next(iter(report["samples"].values()))
                            samples[label].extend(sample_values)
                            peak = re.search(
                                r"peak group RSS (\d+) MiB", result.stdout + result.stderr
                            )
                            if peak is None:
                                raise RuntimeError(f"{name}: missing memory guard result")
                            peaks[label] = max(peaks[label], int(peak[1]))
                            identities[label] = {
                                key: report[key]
                                for key in (
                                    "native_library",
                                    "action_library",
                                    "core",
                                    "build_settings",
                                    "affinity",
                                    "release",
                                    "python_version",
                                )
                                if key in report
                            }
                            identities[label].update(
                                python=str(python),
                                source=str(source.absolute()) if source is not None else None,
                                implementation=implementation,
                            )
                            if label == "baseline":
                                identities[label]["revision"] = args.baseline_ref
                    times = {label: median(values) for label, values in samples.items()}
                    report = {
                        "basis": basis,
                        "units": units,
                        "gates": gates,
                        "threads": threads,
                        "affinity": affinity,
                        "release": "cargo --release",
                        "implementations": {
                            "baseline": args.baseline_implementation,
                            "candidate": args.candidate_implementation,
                        },
                        "peak_terms": expected["peak_terms"],
                        "seconds": times,
                        "ratio": times["candidate"] / times["baseline"],
                        "peak_mib": peaks,
                        "samples": samples,
                        "builds": identities,
                    }
                    reports.append(report)
                    args.out.with_suffix(".json").write_text(json.dumps(reports, indent=2) + "\n")
                    print(case, f"ratio {report['ratio']:.3f}", flush=True)
    lines = [
        "| Basis | Units | Gates | Threads | Peak terms | Baseline ms | Candidate ms | Ratio |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        lines.append(
            f"| {report['basis']} | {report['units']} | {report['gates']} | {report['threads']} | "
            f"{report['peak_terms']:,} | {report['seconds']['baseline'] * 1000:.3f} | "
            f"{report['seconds']['candidate'] * 1000:.3f} | {report['ratio']:.3f} |"
        )
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
