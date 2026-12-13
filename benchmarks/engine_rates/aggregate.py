"""Pool retained samples from matching interleaved AMR campaigns."""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any

from benchmarks.engine_rates.report import load
from benchmarks.engine_rates.run import rates, summary


def aggregate(paths: list[Path], output: Path) -> None:
    """Validate matching work before pooling raw repeat samples."""
    if not paths:
        raise ValueError("at least one campaign is required")
    campaigns = [load(path) for path in paths]
    metadata, first = campaigns[0]
    for current, cases in campaigns[1:]:
        for field in (
            "host",
            "affinity",
            "physical_cores",
            "cpuinfo",
            "native_sha256",
            "runner_sha256",
        ):
            if current[field] != metadata[field]:
                raise ValueError(f"replicates differ for {field}")
        if first.keys() != cases.keys():
            raise ValueError("replicates contain different cases")
    records: list[dict[str, Any]] = [
        {"metadata": {**metadata, "source_campaigns": [p.name for p in paths]}}
    ]
    for key, original in first.items():
        rows = [cases[key] for _, cases in campaigns]
        for row in rows:
            if (
                row["logical_updates"] != original["logical_updates"]
                or row["term_counts"] != original["term_counts"]
            ):
                raise ValueError(f"replicate work differs for {key}")
            if not math.isclose(
                row["expectation"], original["expectation"], rel_tol=1e-9, abs_tol=1e-8
            ):
                raise ValueError(f"replicate expectation differs for {key}")
            for field in ("action_evaluations", "action_branches"):
                if row[field] != original[field]:
                    raise ValueError(f"replicate action work differs for {key}")
        combined: dict[str, Any] = copy.deepcopy(original)
        for clock in ("wall_s", "cpu_s", "action_s"):
            combined[clock] = summary([sample for row in rows for sample in row[clock]["samples"]])
        combined["rates"] = rates(
            original["logical_updates"], combined["wall_s"]["median"], original["workers"]
        )
        combined["replicates"] = len(rows)
        for field, value in original["phases"].items():
            if isinstance(value, float):
                combined["phases"][field] = statistics.median(row["phases"][field] for row in rows)
            elif any(row["phases"][field] != value for row in rows):
                raise ValueError(f"phase work differs for {key} field {field}")
        records.append(combined)
    with output.open("x") as stream:
        stream.write("\n".join(json.dumps(record) for record in records) + "\n")


def main() -> None:
    """Save a pooled campaign without replacing an existing result file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    aggregate(args.inputs, args.output)


if __name__ == "__main__":
    main()
