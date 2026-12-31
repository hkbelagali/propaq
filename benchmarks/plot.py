"""
Draw the figures of the benchmark page from the saved records.

Each figure has a light and a dark SVG file. The dark files use magma on black. The light
files use the indigo and arctic blue map of the website on white. Text becomes paths, so the
files do not need a font in the browser.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator

ROOT = Path(__file__).parent
Record = dict[str, Any]
Theme = dict[str, Any]

THEMES: dict[str, Theme] = {
    "light": {
        "background": "#ffffff",
        "text": "#1a1a1e",
        "muted": "#55555e",
        "grid": "#e4e4e8",
        "series": ["#24134f", "#2560e6", "#6999ea", "#243a9a", "#a5c8e8"],
    },
    "dark": {
        "background": "#000004",
        "text": "#e6e6e9",
        "muted": "#a6a6b0",
        "grid": "#26262a",
        "series": ["#fcf9bb", "#f66c5c", "#d2426f", "#feb47b", "#942c80"],
    },
}
MARKERS = ["o", "s", "D", "^", "v"]
PACKAGES = {
    "propaq": "propaq",
    "PauliPropagation": "PauliPropagation.jl",
    "MajoranaPropagation": "MajoranaPropagation.jl",
    "monoprop": "monoprop",
    "pyrauli": "pyrauli",
    "pauli-prop": "pauli-prop, 1 thread",
}
"""
The packages in the order of their colors. The two Julia packages share a color.
"""
SLOT = {name: max(0, i - (i > 1)) for i, name in enumerate(PACKAGES)}


def load(name: str) -> list[Record]:
    """
    Return the records of a result file, or no records if the file does not exist.
    """
    path = ROOT / "results" / name
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [json.loads(line) for line in lines]


def seconds(record: Record) -> float:
    """
    Return the median time of the repeated calls.
    """
    return statistics.median(record["seconds"])


def select(records: list[Record], **fields: Any) -> list[Record]:
    """
    Return the records whose fields have the given values.
    """
    return [r for r in records if all(r.get(k) == v for k, v in fields.items())]


def power(value: float, _: Any = None, base: int = 10) -> str:
    """
    Format a power of the base.
    """
    return f"${base}^{{{round(math.log(value, base))}}}$"


def log_y(axes: Axes, base: int = 10) -> None:
    """
    Set a logarithmic y axis with ticks at the powers of the base only.
    """
    axes.set_yscale("log", base=base)
    low, high = axes.get_ylim()
    first = math.floor(math.log(low, base) + 0.02)
    last = max(math.ceil(math.log(high, base) - 0.02), first + 1)
    axes.set_ylim(min(low, float(base) ** first), max(high, float(base) ** last))
    axes.yaxis.set_major_locator(LogLocator(base, numticks=20))
    axes.yaxis.set_minor_locator(NullLocator())
    axes.yaxis.set_major_formatter(FuncFormatter(partial(power, base=base)))


def line(axes: Axes, theme: Theme, slot: int, x: list[Any], y: list[float], label: str) -> None:
    """
    Draw one series with the color and marker of its slot.
    """
    axes.plot(
        x,
        y,
        color=theme["series"][slot],
        marker=MARKERS[slot],
        markersize=5.5,
        linewidth=1.8,
        markeredgecolor=theme["background"],
        markeredgewidth=0.8,
        label=label,
        zorder=5 - slot,
    )


def panels(theme: Theme, rows: int, columns: int, height: float) -> tuple[Any, list[Axes]]:
    """
    Return a figure and its axes in reading order.
    """
    figure, grid = plt.subplots(rows, columns, figsize=(8.6, height), squeeze=False)
    axes = list(grid.flat)
    for item in axes:
        item.grid(axis="y", color=theme["grid"], linewidth=0.8)
        item.set_axisbelow(True)
        item.spines[["top", "right"]].set_visible(False)
        item.tick_params(length=0)
    return figure, axes


def legend(figure: Any, axes: list[Axes], columns: int) -> None:
    """
    Put one legend for all panels above them.
    """
    entries: dict[str, Any] = {}
    for item in axes:
        for handle, label in zip(*item.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    names = [n for n in (*PACKAGES.values(), *entries) if n in entries]
    names = list(dict.fromkeys(names))
    figure.legend(
        [entries[n] for n in names], names, loc="outside upper left", ncols=columns, frameon=False
    )


def version_axis(axes: Axes, versions: list[str]) -> None:
    """
    Label the x axis with every version, so a missing result stays visible as a gap.
    """
    axes.set_xlim(-0.4, len(versions) - 0.6)
    axes.xaxis.set_major_locator(FixedLocator(range(len(versions))))
    axes.set_xticks(range(len(versions)), [v.removeprefix("0.") for v in versions])


def history(
    theme: Theme,
    versions: list[str],
    cases: list[tuple[str, dict[str, Any]]],
    value: Any,
    unit: str,
) -> Any:
    """
    Draw one panel for each case with the versions on the x axis.
    """
    records = load("versions.jsonl")
    columns = min(3, len(cases))
    rows = math.ceil(len(cases) / columns)
    figure, axes = panels(theme, rows, columns, 2.35 * rows + 0.2)
    for index, (item, (title, fields)) in enumerate(zip(axes, cases)):
        found = {r["version"]: value(r) for r in select(records, **fields)}
        y = [found.get(v, math.nan) for v in versions]
        line(item, theme, 0, list(range(len(versions))), y, title)
        log_y(item)
        version_axis(item, versions)
        item.set_title(title)
        if index % columns == 0:
            item.set_ylabel(unit)
        if index >= len(cases) - columns:
            item.set_xlabel("propaq version 0.x")
    for item in axes[len(cases) :]:
        item.set_visible(False)
    return figure


EQUAL = [
    ("Ising", {"case": "ising_weight"}),
    ("Hubbard", {"case": "hubbard_weight"}),
    ("Kicked Ising", {"case": "kicked_ising_weight"}),
    ("Kicked Ising with noise", {"case": "kicked_ising_noise"}),
    ("Cluster Jastrow", {"case": "ucj_weight"}),
    ("Hybrid contraction", {"case": "hybrid"}),
]
"""
The small cases in which every version keeps the same terms.
"""

LARGE_EQUAL = [
    ("Ising, 100 qubits", {"case": "ising_large_weight"}),
    ("Hubbard, 72 orbitals", {"case": "hubbard_large_weight"}),
    ("Kicked Ising, 127 qubits", {"case": "kicked_ising_large_weight"}),
]
"""
The large cases in which every version keeps the same terms.
"""

LARGE = [
    ("Ising, 20 steps", {"case": "ising_large", "steps": 20}),
    ("Hubbard, 20 steps", {"case": "hubbard_large", "steps": 20}),
    ("Kicked Ising, 20 steps", {"case": "kicked_ising_large", "steps": 20}),
    ("Ising, 30 steps", {"case": "ising_large", "steps": 30}),
    ("Hubbard, 10 steps", {"case": "hubbard_large", "steps": 10}),
]
"""
The large cases with a coefficient cutoff. The version figure shows the first three.
"""


def versions_time(theme: Theme, versions: list[str]) -> Any:
    """
    Draw the time of the large cases with equal work.
    """
    return history(theme, versions, LARGE_EQUAL, seconds, "time (s)")


def versions_small(theme: Theme, versions: list[str]) -> Any:
    """
    Draw the time of the small cases with equal work.
    """
    return history(theme, versions, EQUAL, seconds, "time (s)")


def versions_cutoff(theme: Theme, versions: list[str]) -> Any:
    """
    Draw the time and the final terms of the large cases with a coefficient cutoff.
    """
    cases = LARGE[:3]
    records = load("versions.jsonl")
    figure, axes = panels(theme, 2, 3, 4.9)
    for index, item in enumerate(axes):
        title, fields = cases[index % 3]
        found = {r["version"]: r for r in select(records, **fields)}
        value = seconds if index < 3 else (lambda r: r["final_terms"])
        y = [value(found[v]) if v in found else math.nan for v in versions]
        line(item, theme, 0, list(range(len(versions))), y, title)
        log_y(item)
        version_axis(item, versions)
        if index < 3:
            item.set_title(title)
        else:
            item.set_xlabel("propaq version 0.x")
    axes[0].set_ylabel("time (s)")
    axes[3].set_ylabel("final terms")
    return figure


def versions_memory(theme: Theme, versions: list[str]) -> Any:
    """
    Draw the peak memory of the large cases with equal work.
    """
    return history(
        theme, versions, LARGE_EQUAL, lambda r: r["peak_rss_mib"] / 1024, "peak memory (GiB)"
    )


def versions_surrogate(theme: Theme, versions: list[str]) -> Any:
    """
    Draw the time to build and to evaluate a surrogate.
    """
    cases = [
        ("Surrogate build", {"case": "surrogate_build", "steps": 3}),
        ("Surrogate evaluation", {"case": "surrogate_evaluate"}),
    ]
    return history(theme, versions, cases, seconds, "time (s)")


def threads(theme: Theme, versions: list[str]) -> Any:
    """
    Draw the time against the number of threads for three versions.

    The dotted line divides the time of version 0.2.0 with one thread by the number of threads.
    """
    records = select(load("versions.jsonl"), case="threads")
    figure, (axes,) = panels(theme, 1, 1, 3.3)
    for slot, version in enumerate(v for v in ("0.2.0", "0.1.8", "0.1.2") if v in versions):
        points = sorted((r["threads"], seconds(r)) for r in select(records, version=version))
        line(axes, theme, slot, [p[0] for p in points], [p[1] for p in points], version)
    counts = [1, 2, 4, 8, 16, 32, 64]
    (single,) = select(records, version="0.2.0", threads=1)
    axes.plot(
        counts,
        [seconds(single) / count for count in counts],
        color=theme["muted"],
        linestyle=":",
        linewidth=1.8,
        label="ideal scaling",
        zorder=2,
    )
    log_y(axes, 2)
    axes.set_xscale("log", base=2)
    axes.set_xticks(counts, [str(count) for count in counts])
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set_xlabel("threads")
    axes.set_ylabel("time (s)")
    legend(figure, [axes], 4)
    return figure


def rust_engine(theme: Theme, versions: list[str]) -> Any:
    """
    Draw the Criterion times of the engine at 1 and 64 threads.

    The dotted line divides the time with one thread by 64 for each version.
    """
    records = load("rust.jsonl")
    cases = [
        ("65 536 terms, 32 gates", "engine/merge_65536"),
        ("1 048 576 terms, 32 gates", "engine/merge_1048576"),
        ("Ising, 6 steps, weight 6", "engine/ising_6"),
    ]
    figure, axes = panels(theme, 1, 3, 3.4)
    for index, (item, (title, name)) in enumerate(zip(axes, cases)):
        for slot, count in enumerate((64, 1)):
            found = {
                r["version"]: r["median_ns"] / 1e9 for r in select(records, id=f"{name}/{count}")
            }
            y = [found.get(v, math.nan) for v in versions]
            label = "1 thread" if count == 1 else f"{count} threads"
            line(item, theme, slot, list(range(len(versions))), y, label)
        item.plot(
            range(len(versions)),
            [value / 64 for value in y],
            color=theme["muted"],
            linestyle=":",
            linewidth=1.8,
            label="ideal scaling to 64 threads",
            zorder=2,
        )
        log_y(item, 2)
        version_axis(item, versions)
        item.set_title(title)
        item.set_xlabel("propaq version 0.x")
    axes[0].set_ylabel("time (s)")
    legend(figure, axes, 3)
    return figure


def error_inset(axes: Axes, theme: Theme, records: list[Record]) -> None:
    """
    Draw the error of each package against the published exact values above the time lines.
    """
    exact = json.loads((ROOT / "results/published.json").read_text(encoding="utf-8"))["values"]
    low, high = axes.get_ylim()
    axes.set_ylim(low, high * (high / low) ** 1.05)
    axes.yaxis.set_major_locator(FixedLocator([t for t in axes.get_yticks() if t <= high * 1.01]))
    inset = axes.inset_axes((0.16, 0.6, 0.84, 0.31))
    for package, label in PACKAGES.items():
        points = sorted(
            (r["steps"], abs(r["value"] - exact[f"kicked_ising_reference:{r['steps']}"]))
            for r in select(records, package=package)
        )
        if points:
            line(inset, theme, SLOT[package], *map(list, zip(*points)), label)
    for item in inset.lines:
        item.set(markersize=4, linewidth=1.3)
    log_y(inset)
    inset.spines[["top", "right"]].set_visible(False)
    inset.tick_params(length=0, labelsize=8.5)
    inset.grid(axis="y", color=theme["grid"], linewidth=0.8)
    inset.set_xticks(axes.get_xticks())
    inset.set_title("absolute error", fontsize=9)


def packages_time(theme: Theme, _: list[str]) -> Any:
    """
    Draw the time of each package against the number of steps.

    The numbers of terms differ widely for the kicked Ising model. An inset shows the errors.
    """
    records = load("packages.jsonl")
    cases = [("Ising", "ising"), ("Kicked Ising", "kicked_ising"), ("Hubbard", "hubbard")]
    figure, axes = panels(theme, 1, 3, 4.6)
    for item, (title, case) in zip(axes, cases):
        for package, label in PACKAGES.items():
            points = sorted(
                (r["steps"], seconds(r)) for r in select(records, case=case, package=package)
            )
            if points:
                line(item, theme, SLOT[package], *map(list, zip(*points)), label)
        log_y(item)
        item.set_xticks(sorted({r["steps"] for r in select(records, case=case)}))
        if case == "kicked_ising":
            error_inset(item, theme, select(records, case=case))
        item.set_title(title)
        item.set_xlabel("Trotter steps" if case != "kicked_ising" else "steps")
    axes[0].set_ylabel("time (s)")
    legend(figure, axes, 3)
    return figure


FIGURES: dict[str, Callable[[Theme, list[str]], Any]] = {
    "versions-time": versions_time,
    "versions-small": versions_small,
    "versions-cutoff": versions_cutoff,
    "versions-memory": versions_memory,
    "versions-surrogate": versions_surrogate,
    "threads": threads,
    "rust-engine": rust_engine,
    "packages-time": packages_time,
}


def style(theme: Theme, family: str) -> dict[str, Any]:
    """
    Return the Matplotlib settings of a theme.
    """
    return {
        "font.family": family,
        "font.size": 10.5,
        "mathtext.fontset": "custom",
        **{f"mathtext.{name}": family for name in ("rm", "it", "bf", "cal")},
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "axes.facecolor": theme["background"],
        "figure.facecolor": theme["background"],
        "axes.edgecolor": theme["muted"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": theme["muted"],
        "xtick.labelcolor": theme["muted"],
        "ytick.labelcolor": theme["muted"],
        "text.color": theme["text"],
        "legend.labelcolor": theme["text"],
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.12,
        "figure.constrained_layout.h_pad": 0.1,
        "svg.hashsalt": "propaq",
    }


def main() -> None:
    """
    Write the light and dark files of every figure.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "docs/assets/benchmarks")
    parser.add_argument("--font", type=Path, help="a static TrueType file of Source Sans 3")
    parser.add_argument("--only", choices=FIGURES, nargs="*")
    args = parser.parse_args()
    family = "DejaVu Sans"
    if args.font:
        font_manager.fontManager.addfont(args.font)
        family = font_manager.FontProperties(fname=args.font).get_name()
    args.output.mkdir(parents=True, exist_ok=True)
    versions = sorted({r["version"] for r in load("versions.jsonl")})
    for mode, theme in THEMES.items():
        with plt.rc_context(style(theme, family)):
            for name in args.only or FIGURES:
                figure = FIGURES[name](theme, versions)
                figure.savefig(args.output / f"{name}-{mode}.svg", metadata={"Date": None})
                plt.close(figure)


if __name__ == "__main__":
    main()
