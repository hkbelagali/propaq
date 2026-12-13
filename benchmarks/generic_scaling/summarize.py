"""Summarize repeated core controls and export the measured runtime chart."""

import argparse
import json
import statistics
from pathlib import Path
from typing import TypedDict


class _CaseSummary(TypedDict):
    """Recorded timings for one matched pair of implementation controls."""

    basis: str
    terms: int
    workers: int
    baseline_seconds: float
    candidate_seconds: float
    speedup: float
    samples_per_variant: int
    baseline_range: list[float]
    candidate_range: list[float]


def main() -> None:
    """Pool the two confirmation blocks for each implementation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    grouped: dict[tuple[str, str, int, int], list[float]] = {}
    maximum_error = 0.0
    for variant in ("baseline", "lean"):
        for label in ("a", "b", "million"):
            filename = (
                f"{variant}-{label}-{args.job}.jsonl"
                if label != "million"
                else f"{variant}-million-{args.job}.jsonl"
            )
            lines = (args.results / filename).read_text().splitlines()
            metadata = json.loads(lines[0])["metadata"]
            if metadata["physical_cores"] != 64 or not metadata["host"].startswith("amr-"):
                raise ValueError("expected the recorded 64-core AMR controls")
            for line in lines[1:]:
                row = json.loads(line)
                key = (variant, row["basis"], row["count"], row["workers"])
                grouped.setdefault(key, []).extend(row["samples"])
                maximum_error = max(maximum_error, row["max_error"])
    rows: list[_CaseSummary] = []
    for variant, basis, count, workers in grouped:
        if variant != "baseline":
            continue
        before = grouped[variant, basis, count, workers]
        after = grouped["lean", basis, count, workers]
        baseline = statistics.median(before)
        candidate = statistics.median(after)
        rows.append(
            {
                "basis": basis,
                "terms": count,
                "workers": workers,
                "baseline_seconds": baseline,
                "candidate_seconds": candidate,
                "speedup": baseline / candidate,
                "samples_per_variant": len(before),
                "baseline_range": [min(before), max(before)],
                "candidate_range": [min(after), max(after)],
            }
        )
    summary = {"job": args.job, "maximum_coefficient_error": maximum_error, "cases": rows}
    (args.results / f"summary-{args.job}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if args.plot is not None:
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for axis, count in zip(axes, (262144, 1048576), strict=True):
            selected = [row for row in rows if row["terms"] == count and row["workers"] == 64]
            for index, row in enumerate(selected):
                axis.barh(index - 0.18, row["baseline_seconds"] * 1000, height=0.34, color="0.65")
                axis.barh(
                    index + 0.18, row["candidate_seconds"] * 1000, height=0.34, color="#2377a4"
                )
                axis.text(
                    row["baseline_seconds"] * 1000 + 8,
                    index,
                    f"{row['speedup']:.2f}x",
                    va="center",
                )
            axis.set_yticks(range(len(selected)), [row["basis"] for row in selected])
            axis.invert_yaxis()
            axis.set_xlabel("Median core runtime in ms")
            axis.set_title(f"{count:,} terms and 64 workers")
            axis.set_xlim(right=max(row["baseline_seconds"] for row in selected) * 1200)
        figure.suptitle("Generic engine on AMD EPYC 7H12\nGray baseline and blue optimized")
        figure.savefig(args.plot, dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    main()
