"""
Write the tables of the benchmark page from the saved records.

Each table is a named section of one Markdown file. The page includes the sections.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

from plot import EQUAL, LARGE, LARGE_EQUAL, PACKAGES, ROOT, Record, load, seconds, select

Cell = Callable[[list[Record]], str]


def duration(value: float) -> str:
    """
    Format a time with three significant digits and a suitable unit.
    """
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
        if value >= scale or unit == "ns":
            return f"{digits(value / scale)} {unit}"
    raise AssertionError


def digits(value: float) -> str:
    """
    Format a number with three significant digits and no exponent.
    """
    return f"{value:.0f}" if value >= 100 else f"{value:.3g}" if value < 1 else f"{value:#.3g}"


def natural(name: str) -> list[tuple[int, str]]:
    """
    Return a sort key that puts the numbers of a benchmark name in numeric order.
    """
    return [(int(part), "") if part.isdigit() else (0, part) for part in name.split("/")]


def table(header: list[str], rows: list[list[str]]) -> str:
    """
    Return a Markdown table. The first column has left alignment.
    """
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def time_cell(found: list[Record]) -> str:
    """
    Return the median time of the only record, or a dash.
    """
    return duration(seconds(found[0])) if found else "—"


def terms_cell(found: list[Record]) -> str:
    """
    Return the number of final terms of the only record, or a dash.
    """
    return f"{found[0]['final_terms']:,}" if found else "—"


def by_version(records: list[Record], cases: list[tuple[str, dict[str, Any]]], cell: Cell) -> str:
    """
    Return a table with one row for each case and one column for each version.
    """
    versions = sorted({r["version"] for r in records})
    rows = [[t, *(cell(select(records, version=v, **f)) for v in versions)] for t, f in cases]
    return table(["Case", *versions], rows)


def by_package(records: list[Record], case: str) -> str:
    """
    Return the time and the final terms of each package at each number of steps.
    """
    found = select(records, case=case)
    names = [name for name in PACKAGES if select(found, package=name)]
    rows = []
    for steps in sorted({r["steps"] for r in found}):
        row = [select(found, package=name, steps=steps) for name in names]
        rows.append([str(steps), *(f"{time_cell(r)}<br>{terms_cell(r)}" for r in row)])
    return table(["Steps", *(PACKAGES[n] for n in names)], rows)


def large_by_package(records: list[Record]) -> str:
    """
    Return the time and the final terms of each package on the large cases.
    """
    names = [n for n in PACKAGES if any(select(records, package=n, **f) for _, f in LARGE)]
    rows = []
    for title, fields in LARGE:
        row = [select(records, package=name, **fields) for name in names]
        rows.append([title, *(f"{time_cell(r)}<br>{terms_cell(r)}" for r in row)])
    return table(["Case", *(PACKAGES[n] for n in names)], rows)


def published_errors(records: list[Record]) -> str:
    """
    Return the errors of the kicked Ising cases against the published exact values.
    """
    exact = json.loads((ROOT / "results/published.json").read_text(encoding="utf-8"))["values"]
    found = select(records, case="kicked_ising_accuracy", package="propaq")
    cutoffs = sorted({r["cutoff"] for r in found}, reverse=True)
    rows = []
    for steps in sorted({r["steps"] for r in found}):
        value = exact[f"kicked_ising_reference:{steps}"]
        row = [str(steps), f"{value:.5f}"]
        for cutoff in cutoffs:
            for record in select(found, steps=steps, cutoff=cutoff):
                mantissa, power = f"{abs(record['value'] - value):.1e}".split("e")
                row.append(f"${mantissa} \\times 10^{{{int(power)}}}$")
        rows.append(row)
    names = [f"Cutoff $10^{{{round(math.log10(c))}}}$" for c in cutoffs]
    return table(["Steps", "Exact value", *names], rows)


def first_calls(records: list[Record]) -> str:
    """
    Return the first and the median time of the cases with equal work in the newest version.
    """
    newest = select(records, version=max(r["version"] for r in records))
    rows = []
    for title, fields in LARGE_EQUAL + EQUAL:
        for record in select(newest, **fields):
            rows.append([title, duration(record["first_seconds"]), duration(seconds(record))])
    return table(["Case", "First call", "Later calls"], rows)


def rust_series(records: list[Record]) -> str:
    """
    Return the Criterion medians that exist in more than one version.
    """
    versions = sorted({r["version"] for r in records})
    rows = []
    for name in sorted({r["id"] for r in records}, key=natural):
        found = {r["version"]: r for r in select(records, id=name)}
        if len(found) > 1:
            cells = [duration(found[v]["median_ns"] / 1e9) if v in found else "—" for v in versions]
            rows.append([f"`{name}`", *cells])
    return table(["Benchmark", *versions], rows)


def rust_components(records: list[Record]) -> str:
    """
    Return the Criterion medians that exist only in the newest version.
    """
    rows = []
    for name in sorted({r["id"] for r in records}, key=natural):
        found = select(records, id=name)
        if len(found) == 1:
            median = found[0]["median_ns"]
            count = (found[0]["throughput"] or {}).get("Elements")
            rate = duration(median / count / 1e9) if count else "—"
            rows.append([f"`{name}`", duration(median / 1e9), f"{count:,}" if count else "—", rate])
    return table(["Benchmark", "Time", "Elements", "Time per element"], rows)


def main() -> None:
    """
    Write all sections to `results/tables.md`.
    """
    versions, packages, rust = (load(f"{n}.jsonl") for n in ("versions", "packages", "rust"))
    cutoff = [
        ("Ising, 18 steps", {"case": "ising", "steps": 18}),
        ("Hubbard, 10 steps", {"case": "hubbard", "steps": 10}),
        ("Kicked Ising, 12 steps", {"case": "kicked_ising", "steps": 12}),
    ]
    surrogate = [
        ("Surrogate build", {"case": "surrogate_build", "steps": 3}),
        ("Surrogate evaluation", {"case": "surrogate_evaluate"}),
    ]
    sections = {
        "large-equal": by_version(versions, LARGE_EQUAL, time_cell),
        "large-equal-terms": by_version(versions, LARGE_EQUAL, terms_cell),
        "large-cutoff": by_version(versions, LARGE, time_cell),
        "large-cutoff-terms": by_version(versions, LARGE, terms_cell),
        "large-packages": large_by_package(packages),
        "accuracy": published_errors(packages),
        "equal": by_version(versions, EQUAL, time_cell),
        "equal-terms": by_version(versions, EQUAL, terms_cell),
        "cutoff": by_version(versions, cutoff, time_cell),
        "cutoff-terms": by_version(versions, cutoff, terms_cell),
        "surrogate": by_version(versions, surrogate, time_cell),
        "first": first_calls(versions),
        "ising": by_package(packages, "ising"),
        "kicked-ising": by_package(packages, "kicked_ising"),
        "hubbard": by_package(packages, "hubbard"),
        "rust-series": rust_series(rust),
        "rust-components": rust_components(rust),
    }
    text = "\n".join(
        f"<!-- --8<-- [start:{name}] -->\n{body}\n<!-- --8<-- [end:{name}] -->\n"
        for name, body in sections.items()
    )
    (ROOT / "results/tables.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
