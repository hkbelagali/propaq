"""Plot committed partial trajectories without treating truncation error as a test failure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.dirac_paper.status import read_checkpoint


def main() -> None:
    """Export the completed physical time points and operator growth snapshots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--prefix", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(len(args.roots), 2, figsize=(11, 3.5 * len(args.roots)), squeeze=False)
    for root, (values_axis, terms_axis) in zip(args.roots, axes, strict=True):
        state = read_checkpoint(root)
        if state is None:
            for axis in (values_axis, terms_axis):
                axis.text(
                    0.5,
                    0.5,
                    f"{root.name}\nNo checkpoint yet",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
                axis.set_axis_off()
            continue
        config, points = state["config"], state["records"]
        values_axis.plot(
            [p["time"] for p in points],
            [p["reference"] for p in points],
            color="#d97706",
            label="Fixed-sector Trotter reference",
        )
        values_axis.plot(
            [p["time"] for p in points],
            [p["doublons"] for p in points],
            color="#2563eb",
            marker="o",
            markersize=4,
            label="Dirac, coefficient cutoff 0.001",
        )
        values_axis.set_title(
            f"6 x 6, U/t={config['interaction']:g}, completed time {points[-1]['time']:.1f}"
        )
        values_axis.set_xlabel("Completed physical time")
        values_axis.set_ylabel("Doublon count")
        values_axis.legend(fontsize=8)
        events = state["events"]
        gates = [0] + [
            (event["step_in_progress"] - 1) * state["gates_per_step"] + event["gates_done"]
            for event in events
        ]
        counts = [points[0]["terms"]] + [event["terms"] for event in events]
        terms_axis.plot(gates, counts, color="#2563eb")
        terms_axis.set_yscale("log")
        terms_axis.set_xlabel("Processed gates, including partial time steps")
        terms_axis.set_ylabel("Retained terms")
        terms_axis.set_title(f"Checkpoint generation {state['generation']}")
        for axis in (values_axis, terms_axis):
            axis.grid(alpha=0.2)
    fig.suptitle("Full interacting attempts toward time 12. Checkpoint snapshots only.")
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(args.prefix.with_suffix(suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
