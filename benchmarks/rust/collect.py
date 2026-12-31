"""
Convert the estimates of Criterion to one JSON record for each benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from measure import cpu_model


def main() -> None:
    """
    Append the results of one propaq version to the output file.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("version")
    parser.add_argument("folder", type=Path, help="the criterion folder in the Cargo target")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = []
    for path in sorted(args.folder.rglob("new/benchmark.json")):
        benchmark = json.loads(path.read_text(encoding="utf-8"))
        estimates = json.loads(path.with_name("estimates.json").read_text(encoding="utf-8"))
        median = estimates["median"]
        records.append(
            {
                "version": args.version,
                "id": benchmark["full_id"],
                "throughput": benchmark["throughput"],
                "median_ns": median["point_estimate"],
                "low_ns": median["confidence_interval"]["lower_bound"],
                "high_ns": median["confidence_interval"]["upper_bound"],
                "cpu": cpu_model(),
                "host": platform.node(),
                "job": os.environ.get("SLURM_JOB_ID"),
            }
        )
    with args.output.open("a", encoding="utf-8") as output:
        output.writelines(json.dumps(record) + "\n" for record in records)
    print(f"{args.version}: {len(records)} benchmarks")


if __name__ == "__main__":
    main()
