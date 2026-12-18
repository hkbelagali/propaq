"""Plot saved Lindblad trajectories without importing the propagation runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def main() -> None:
    """Save population, coherence, and convergence plots as PNG, SVG, and PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/open_systems/results"))
    args = parser.parse_args()
    summary = json.loads((args.input / "summary.json").read_text(encoding="utf-8"))
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "savefig.dpi": 180,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), constrained_layout=True)
    colors = ("#6C737D", "#0072B2", "#D55E00")
    decay = np.genfromtxt(args.input / "decay.csv", delimiter=",", names=True)
    gamma = summary["cases"]["decay"]["gamma"]
    ax = axes[0, 0]
    ax.plot(decay["time"], decay["p_excited"], color=colors[1], label="propaq / LLVM")
    sample = slice(None, None, max(1, len(decay) // 22))
    ax.plot(
        decay["time"][sample],
        np.exp(-gamma * decay["time"][sample]),
        "o",
        markersize=4,
        markerfacecolor="white",
        color="black",
        label=r"Analytic $e^{-\gamma t}$",
    )
    ax.set(title="A  Spontaneous decay, no drive", ylabel="Excited-state population")
    ax.legend(frameon=False)
    ax = axes[0, 1]
    for name, color in zip(("closed", "weak_decay", "strong_decay"), colors, strict=True):
        data = np.genfromtxt(args.input / f"{name}.csv", delimiter=",", names=True)
        rate = summary["cases"][name]["gamma"]
        label = rf"$\gamma={rate:g}$"
        ax.plot(data["time"], data["p_excited"], color=color, label=label)
        sample = slice(None, None, max(1, len(data) // 24))
        ax.plot(
            data["time"][sample],
            data["p_excited_exact"][sample],
            "o",
            markersize=3,
            markerfacecolor="white",
            color=color,
        )
        axes[1, 0].plot(data["time"], data["y"], color=color, label=label)
        axes[1, 0].plot(
            data["time"][sample],
            data["y_exact"][sample],
            "o",
            markersize=3,
            markerfacecolor="white",
            color=color,
        )
    ax.set(title=r"B  Damped Rabi oscillations, $\Omega=2$", ylabel="Excited-state population")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    axes[1, 0].set(title="C  Coherence from evolved Y", ylabel=r"$\langle Y\rangle$")
    axes[1, 0].axhline(0, color="#DDDDDD", linewidth=0.8, zorder=0)
    legend = [
        Line2D([0], [0], color="black", label="propaq / LLVM"),
        Line2D(
            [0],
            [0],
            color="black",
            marker="o",
            markerfacecolor="white",
            linestyle="none",
            label="Dense Lindblad reference",
        ),
    ]
    axes[1, 0].legend(handles=legend, frameon=False, fontsize=9)
    dt = np.array([row["dt"] for row in summary["convergence"]])
    error = np.array([row["max_error"] for row in summary["convergence"]])
    ax = axes[1, 1]
    ax.loglog(dt, error, "o-", color=colors[1], label="Max XYZ error over trajectory")
    ax.loglog(dt, error[-1] * (dt / dt[-1]) ** 2, "--", color=colors[2], label=r"$\Delta t^2$")
    ax.set(
        title=f"D  Second-order convergence, slope {summary['observed_order']:.3f}",
        xlabel=r"Time step $\Delta t$",
        ylabel="Absolute observable error",
    )
    ax.legend(frameon=False, fontsize=9)
    for index in ((0, 0), (0, 1), (1, 0)):
        axes[index].set_xlabel("Time")
        axes[index].set_xlim(0, summary["final_time"])
    for ax in axes.flat:
        ax.grid(alpha=0.18)
    fig.suptitle(
        "Lindblad dynamics from Heisenberg propagation\n"
        r"Pauli basis $\{I,X,Y,Z\}$, initial state $|1\rangle$, no truncation",
        fontsize=14,
    )
    for extension in ("png", "svg", "pdf"):
        fig.savefig(args.input / f"lindblad_dynamics.{extension}")
    plt.close(fig)


if __name__ == "__main__":
    main()
