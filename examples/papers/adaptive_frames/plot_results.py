"""Plot the saved Figure 3 endpoint comparisons without rerunning propagation."""

import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def main() -> None:
    """Export the measured squared-error curves as PNG and PDF figures."""
    directory = Path(__file__).parent / "results"
    files = ["lambda1-t1.5.json", "lambda0.25-t3.json"]
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for axis, filename in zip(axes, files, strict=True):
        case = json.loads((directory / filename).read_text(encoding="utf-8"))["case"]
        budgets = [row["budget"] for row in case["rows"]]
        for label, marker, name in [
            ("fixed", "o", "Fixed frames"),
            ("adaptive", "s", "Adaptive frames"),
        ]:
            axis.plot(
                budgets,
                [row[label]["squared_hs_error"] for row in case["rows"]],
                marker=marker,
                label=name,
            )
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks(budgets, labels=[str(value) for value in budgets])
        axis.set_xlabel("Retained string budget")
        axis.set_ylabel("Squared normalized Hilbert-Schmidt error")
        axis.set_title(rf"$\lambda={case['lambda']:g}$, $t={case['time']:g}$")
        gain = case["rows"][-1]["error_gain"]
        axis.text(
            0.04,
            0.05,
            f"{gain:.1f}x error reduction at 16,384 strings",
            transform=axis.transAxes,
            fontsize=8,
        )
        axis.grid(True, which="both", alpha=0.2)
        axis.legend(fontsize=8)
    figure.savefig(directory / "figure3-endpoints.png", dpi=200)
    figure.savefig(directory / "figure3-endpoints.pdf")


if __name__ == "__main__":
    main()
