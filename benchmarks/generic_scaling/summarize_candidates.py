"""Compare matched generic engine candidates within each AMR allocation."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.generic_scaling.summarize_cpu import summarize


def summarize_job(base: Path, job: str) -> dict[str, Any]:
    """Validate frozen builds and compare samples against the same node's control."""
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    programs: dict[tuple[int, str], set[str]] = defaultdict(set)
    hosts: set[str] = set()
    paths = sorted((base / "results").glob(f"round3-*-{job}.jsonl"))
    if len(paths) != 16:
        raise ValueError(f"comparison {job} is incomplete")
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        header = rows[0]
        metadata = header["metadata"]
        hosts.add(metadata["host"])
        if metadata["physical_cores"] != 64 or not metadata["host"].startswith("amr-"):
            raise ValueError(f"invalid AMR allocation in {path}")
        variant = Path(metadata["core_path"]).stem.removeprefix("round3-")
        manifest = json.loads((base / "round3" / f"{variant}.build.json").read_text())
        binary = base / f"round3-{variant}.so"
        if (
            metadata["core_sha256"] != manifest["binary_sha256"]
            or hashlib.sha256(binary.read_bytes()).hexdigest() != manifest["binary_sha256"]
        ):
            raise ValueError(f"binary hash mismatch in {path}")
        if len(rows) != 5:
            raise ValueError(f"missing basis results in {path}")
        for row in rows[1:]:
            if row["max_error"] != 0 or set(row["counts"]) != {row["count"]}:
                raise ValueError(f"closed-state correctness differs in {path}")
            grouped[row["gates"], row["basis"], variant].append(row)
            programs[row["gates"], row["basis"]].add(row["program"])
    if len(hosts) != 1 or any(len(values) != 1 for values in programs.values()):
        raise ValueError(f"hardware or generated programs differ within {job}")
    if {gates for gates, _basis, _variant in grouped} != {16, 129}:
        raise ValueError(f"missing circuit lengths in {job}")
    cases: dict[tuple[int, str, str], dict[str, Any]] = {}
    for key, rows in grouped.items():
        if len(rows) != 2:
            raise ValueError(f"expected forward and reverse blocks for {key}")
        samples = [sample for row in rows for sample in row["samples"]]
        cases[key] = {
            "gates": key[0],
            "basis": key[1],
            "variant": key[2],
            "samples": samples,
            "median_seconds": statistics.median(samples),
            "range_seconds": [min(samples), max(samples)],
            "block_medians_seconds": [row["median"] for row in rows],
            "scan_seconds": statistics.median(
                sample["scan"] for row in rows for sample in row["diagnostics"]
            ),
            "absorb_seconds": statistics.median(
                sample["absorb"] for row in rows for sample in row["diagnostics"]
            ),
            "context_switches": statistics.median(
                count for row in rows for count in row["context_switches"]
            ),
            "maximum_error": 0,
        }
    for (gates, basis, _variant), case in cases.items():
        control = cases[gates, basis, "control"]["median_seconds"]
        case["speedup"] = control / case["median_seconds"]
    return {"job": job, "host": next(iter(hosts)), "cases": list(cases.values())}


def summarize_profiles(base: Path, job: str) -> list[dict[str, Any]]:
    """Normalize complete hardware and telemetry captures for each candidate."""
    results = []
    for variant in ("control", "stream", "stream-copy"):
        path = base / "results" / f"round3-hardware-{variant}-{job}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        checked = [row for row in rows if row.get("kind") == "correctness"]
        if len(checked) != 4 or any(row["maximum_error"] != 0 for row in checked):
            raise ValueError(f"incomplete or incorrect profile in {path}")
        if any(row["returncode"] != 0 for row in rows if row.get("kind") == "report_status"):
            raise ValueError(f"sample report failed in {path}")
        cases = summarize(rows, base / "cpu-artifacts" / job / variant)
        if any(case["bad_counters"] for case in cases):
            raise ValueError(f"hardware counts are unavailable in {path}")
        results.append(
            {
                "variant": variant,
                "host": rows[0]["metadata"]["host"],
                "native_sha256": rows[0]["native_sha256"],
                "telemetry_sha256": rows[0]["telemetry_sha256"],
                "cases": cases,
            }
        )
    return results


def main() -> None:
    """Write numerical comparisons without pooling samples across nodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-job")
    parser.add_argument("--profile-output", type=Path)
    args = parser.parse_args()
    if bool(args.profile_job) != bool(args.profile_output):
        parser.error("profile-job and profile-output must be supplied together")
    base = Path(__file__).resolve().parent
    results = [summarize_job(base, job) for job in args.jobs]
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.profile_job:
        profiles = summarize_profiles(base, args.profile_job)
        args.profile_output.write_text(json.dumps(profiles, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(result["job"], result["host"])
        for case in result["cases"]:
            print(
                case["gates"],
                case["basis"],
                case["variant"],
                f"{case['median_seconds'] * 1000:.3f} ms",
                f"{case['speedup']:.3f}x",
            )


if __name__ == "__main__":
    main()
