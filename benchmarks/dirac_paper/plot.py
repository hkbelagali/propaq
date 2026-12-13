"""Export standalone figures from the validated physics curves."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.dirac_paper.report import label, load


def main() -> None:
    """Save PNG, PDF and CSV artifacts using a plotting-capable environment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    _, cases = load(args.input)
    fig, axes = plt.subplots(
        math.ceil(len(cases) / 2), 2, figsize=(11, 3.25 * math.ceil(len(cases) / 2)), squeeze=False
    )
    csv_rows = []
    for case, axis in zip(cases, axes.flat, strict=False):
        points = case["records"]
        times = [p["time"] for p in points]
        native = [p["value"] if "value" in p else p["doublons"] for p in points]
        axis.plot(
            times,
            [p["trotter_reference"] for p in points],
            color="#d97706",
            linewidth=2,
            label="Matched dense Trotter",
        )
        axis.plot(
            times,
            native,
            color="#2563eb",
            marker="o",
            markersize=3,
            markevery=max(1, len(times) // 20),
            linewidth=1,
            label="Propaq",
        )
        if "exact_hamiltonian" in points[0]:
            axis.plot(
                times,
                [p["exact_hamiltonian"] for p in points],
                color="#374151",
                linestyle="--",
                linewidth=1,
                label="Exact Hamiltonian",
            )
        if case.get("revival"):
            probe = case["revival"]
            axis.axvline(2 * math.pi, color="#9ca3af", linestyle=":", linewidth=1)
            axis.scatter(
                [probe["time"]], [probe["doublons"]], color="#2563eb", marker="*", s=70, zorder=5
            )
        axis.set_title(label(case), fontsize=10)
        axis.set_xlabel("Time")
        axis.set_ylabel("Observable" if "value" in points[0] else "Doublon count")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
        for point, value in zip(points, native, strict=True):
            csv_rows.append(
                {
                    "case": label(case),
                    "time": point["time"],
                    "propaq": value,
                    "trotter_reference": point["trotter_reference"],
                    "exact_hamiltonian": point.get("exact_hamiltonian", ""),
                    "terms": point["terms"],
                    "propagation_s": point["propagation_s"],
                    "readout_s": point.get("readout_s", 0),
                }
            )
    for axis in list(axes.flat)[len(cases) :]:
        axis.set_visible(False)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(args.prefix.with_suffix(suffix), dpi=180)
    plt.close(fig)
    if csv_rows:
        with args.prefix.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
