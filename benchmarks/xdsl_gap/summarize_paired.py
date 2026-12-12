"""Summarize final isolated A/B samples, retaining all raw timing data."""

import json
import sys
from pathlib import Path


def main() -> None:
    """Validate paired samples and write the complete comparison."""
    root = Path(__file__).resolve().parent
    job = sys.argv[1]
    lines = (root / f"paired-results-{job}.log").read_text().splitlines()
    rows = [json.loads(line[7:]) for line in lines if line.startswith("RESULT ")]
    phases = [json.loads(line[7:]) for line in lines if line.startswith("PHASES ")]
    assert len(rows) == 16 and len(phases) == 2, (len(rows), len(phases))
    output = []
    for row in rows:
        assert row["expectation_error"] < 1e-12
        a, b = row["minimum"]["candidate"], row["minimum"]["final"]
        row["minimum_ratio"] = b / a
        row["median_ratio"] = row["median"]["final"] / row["median"]["candidate"]
        output.append(
            f"{row['basis']:8} {row['case']:14} {row['mode']:7} "
            f"{a:.6f} -> {b:.6f} s; min/median ratios "
            f"{row['minimum_ratio']:.3f}/{row['median_ratio']:.3f}"
        )
    for group in phases:
        for key in ["terms", "visited", "emitted", "declined"]:
            assert (
                group["variants"]["candidate"]["phases"][key]
                == group["variants"]["final"]["phases"][key]
            )
        group["nanoseconds_per_thread"] = {}
        for variant, record in group["variants"].items():
            p = record["phases"]
            group["nanoseconds_per_thread"][variant] = {
                "scan_per_visited": p["scan_s"]
                * p["partitions"]
                * p["scan_occupancy"]
                * 1e9
                / p["visited"],
                "absorb_per_emitted": p["absorb_s"]
                * p["partitions"]
                * p["absorb_occupancy"]
                * 1e9
                / p["emitted"],
            }
    summary = {
        "job": job,
        "slurm_log": (root / f"paired-{job}.log").read_text(),
        "cases": rows,
        "phases": phases,
    }
    (root / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "paired_summary.txt").write_text("\n".join(output) + "\n")
    print("\n".join(output))


if __name__ == "__main__":
    main()
