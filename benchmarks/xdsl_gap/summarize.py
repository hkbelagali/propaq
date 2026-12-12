"""Check matched workloads and summarize a completed final Slurm allocation."""

import json
import sys
from pathlib import Path


def main() -> None:
    """Validate recorded workloads and write their runtime comparison."""
    root = Path(__file__).resolve().parent
    job = sys.argv[1]
    records = {}
    for variant in ("candidate", "final"):
        paths = list(root.glob(f"{variant}-{job}-*.log"))
        assert len(paths) == 1, (variant, paths)
        rows = [
            json.loads(line[7:])
            for line in paths[0].read_text().splitlines()
            if line.startswith("RESULT ")
        ]
        assert len(rows) == 10, (variant, len(rows))
        records[variant] = {(row["basis"], row["case"]): row for row in rows}

    summary = {"job": job, "cases": []}
    for key, final in records["final"].items():
        candidate = records["candidate"][key]
        assert final["terms"] == candidate["terms"], key
        assert abs(final["expectation_value"] - candidate["expectation_value"]) < 1e-12, key
        if "phases" in final:
            for name in ("terms", "emitted", "declined"):
                assert final["phases"][name] == candidate["phases"][name], (key, name)
        row = {
            "basis": key[0],
            "case": key[1],
            "terms": final["terms"],
            "expectation_error": abs(final["expectation_value"] - candidate["expectation_value"]),
            "candidate": {name: candidate[name] for name in ("constructor", "runtime", "whole")},
            "final": {name: final[name] for name in ("constructor", "runtime", "whole")},
            "runtime_ratio_min": final["runtime"]["min"] / candidate["runtime"]["min"],
            "runtime_ratio_median": final["runtime"]["median"] / candidate["runtime"]["median"],
            "whole_ratio_min": final["whole"]["min"] / candidate["whole"]["min"],
        }
        summary["cases"].append(row)
        print(
            f"{key[0]:8} {key[1]:14} runtime minimum "
            f"{candidate['runtime']['min']:.6f} -> {final['runtime']['min']:.6f} s; "
            f"min/median ratios {row['runtime_ratio_min']:.3f}/{row['runtime_ratio_median']:.3f}; "
            f"whole minimum {candidate['whole']['min']:.6f} -> {final['whole']['min']:.6f} s"
        )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
