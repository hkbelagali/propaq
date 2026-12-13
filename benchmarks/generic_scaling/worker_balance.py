"""Summarize per-partition work and phase duration samples from an AMR profile."""

import argparse
import json
import statistics
from pathlib import Path


def distribution(values: list[float]) -> dict[str, float]:
    """Return spread measures without treating elapsed time as useful CPU work."""
    mean = statistics.mean(values)
    return {
        "minimum": min(values),
        "mean": mean,
        "maximum": max(values),
        "coefficient_of_variation": statistics.pstdev(values) / mean if mean else 0.0,
        "maximum_over_mean": max(values) / mean if mean else 0.0,
    }


def main() -> None:
    """Keep each profiled run separate from warmed performance measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    summaries = []
    for basis in ("Pauli", "Majorana", "Dirac", "Weyl"):
        path = args.results / f"workers-{basis}-{args.job}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        workers = [row["propaq_worker_stats"] for row in records if "propaq_worker_stats" in row]
        stages = [row["propaq_run_stats"] for row in records if "propaq_run_stats" in row]
        if len(workers) % args.workers:
            raise ValueError(f"incomplete partition records in {path}")
        for offset in range(0, len(workers), args.workers):
            run = workers[offset : offset + args.workers]
            if [row["partition"] for row in run] != list(range(args.workers)):
                raise ValueError("partition records must be complete and ordered")
            gate_count = len(run[0]["scan_ns"])
            if any(len(row["scan_ns"]) != gate_count for row in run):
                raise ValueError("partitions have different scan counts")
            scan_totals = [sum(row["scan_ns"]) for row in run]
            per_gate = [
                distribution([float(row["scan_ns"][gate]) for row in run])
                for gate in range(gate_count)
            ]
            summary = {
                "basis": basis,
                "run": offset // args.workers,
                "scan_total_ns": distribution(scan_totals),
                "absorb_total_ns": distribution([sum(row["absorb_ns"]) for row in run]),
                "input_rows": distribution([sum(row["input_rows"]) for row in run]),
                "output_branches": distribution([sum(row["output_branches"]) for row in run]),
                "scan_per_gate_ns": per_gate,
            }
            if stages:
                summary["stages"] = stages[offset // args.workers]
            summaries.append(summary)
    output = args.results / f"worker-balance-{args.job}.json"
    output.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
