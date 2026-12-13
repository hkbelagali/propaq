"""Summarize matched numeric lowering runs without mixing CPU allocations."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def summarize(base: Path, job: str) -> dict[str, Any]:
    """Validate completed captures and normalize work within each basis."""
    if not (base / "results" / f"round4-{job}.complete.log").exists():
        raise ValueError(f"job {job} is incomplete")
    grouped: dict[tuple[int, str, int], list[dict[str, Any]]] = defaultdict(list)
    headers = []
    counts: dict[tuple[int, str, int], dict[str, Any]] = {}
    hardware: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for path in sorted((base / "results").glob(f"round4-*-{job}.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        header = rows[0]
        headers.append(header)
        if len(rows) != 5 or header["metadata"]["physical_cores"] != 64:
            raise ValueError(f"missing bases or invalid allocation in {path}")
        for row in rows[1:]:
            if row["maximum_error"] != 0 or set(row["counts"]) != {row["terms"]}:
                raise ValueError(f"output or closed-state term counts differ in {path}")
            key = row["gates"], row["basis"], row["limit"]
            if header["arguments"]["telemetry"]:
                units = row["terms"] * (row["gates"] - 1)
                samples = row["telemetry"]
                if not samples or not all(sample["telemetry_enabled"] for sample in samples):
                    raise ValueError(f"missing instrumentation in {path}")
                counts[key] = {
                    "api_calls_per_resident_term_gate": statistics.median(
                        sum(sample["callback_counts"][:-2]) / units for sample in samples
                    ),
                    "allocations_per_resident_term_gate": statistics.median(
                        sample["allocation_counts"][0] / units for sample in samples
                    ),
                    "requested_bytes_per_resident_term_gate": statistics.median(
                        (sample["allocation_counts"][3] + sample["allocation_counts"][4]) / units
                        for sample in samples
                    ),
                    "callback_breakdown": dict(
                        zip(
                            samples[0]["callback_names"], samples[0]["callback_counts"], strict=True
                        )
                    ),
                }
            elif header["arguments"]["hardware"]:
                measured = []
                for sample in row["hardware"]:
                    events = sample["counters"]
                    if any(
                        event["value"] is None or event["coverage_percent"] != 100
                        for event in events
                    ):
                        raise ValueError(f"hardware counts are missing or multiplexed in {path}")
                    values = {event["event"].removesuffix(":u"): event["value"] for event in events}
                    units = row["terms"] * sample["measurement"]["measured_gates"]
                    measured.append(
                        {
                            "category": sample["category"],
                            "instructions_per_resident_term_gate": values["instructions"] / units,
                            "ipc": values["instructions"] / values["cycles"],
                            "cache_misses_per_resident_term_gate": values.get("cache-misses", 0)
                            / units,
                        }
                    )
                hardware[row["basis"], row["limit"]] = measured
            else:
                grouped[key].append(row)
    hosts = {header["metadata"]["host"] for header in headers}
    if len(hosts) != 1 or not next(iter(hosts)).startswith("amr-"):
        raise ValueError(f"hardware differs within job {job}")
    if (
        len({header["native_sha256"] for header in headers if not header["arguments"]["telemetry"]})
        != 1
    ):
        raise ValueError(f"ordinary native engine differs within job {job}")
    cases = []
    for gates, basis in sorted({(g, b) for g, b, _limit in grouped}):
        variants = {}
        hashes: set[str] = set()
        for limit in (0, 8):
            rows = grouped[gates, basis, limit]
            if len(rows) != 2 or len({row["fingerprint"] for row in rows}) != 1:
                raise ValueError(f"missing blocks or changing programs in {job}")
            hashes.update(row["source_hash"] for row in rows)
            samples = [value for row in rows for value in row["samples"]]
            variants[str(limit)] = {
                "samples": samples,
                "median_seconds": statistics.median(samples),
                "range_seconds": [min(samples), max(samples)],
                "compile_seconds": [row["compile_seconds"] for row in rows],
                "llvm_ir_bytes": [row["llvm_ir_bytes"] for row in rows],
                "numeric_helpers": rows[0]["numeric_helpers"],
                "telemetry": counts[gates, basis, limit],
                "hardware": hardware.get((basis, limit), []),
            }
        if len(hashes) != 1:
            raise ValueError(f"basis definitions differ within job {job}")
        cases.append(
            {
                "basis": basis,
                "gates": gates,
                "variants": variants,
                "speedup": variants["0"]["median_seconds"] / variants["8"]["median_seconds"],
                "maximum_error": 0,
            }
        )
    return {"job": job, "host": next(iter(hosts)), "cases": cases}


def main() -> None:
    """Write runtime, callback, allocator, and instruction comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    results = [summarize(base, job) for job in args.jobs]
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(result["job"], result["host"])
        for row in result["cases"]:
            print(row["basis"], row["gates"], row["speedup"])


if __name__ == "__main__":
    main()
