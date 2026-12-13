"""Validate physics curves and report measured end-to-end usability."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reject nonfinite values and disagreement with the matched reference."""
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or "metadata" not in records[0]:
        raise ValueError("physics curves need hardware metadata")
    cases = records[1:]
    for case in cases:
        if not case["records"]:
            raise ValueError("physics curve has no time points")
        previous_time = -1.0
        for point in case["records"]:
            value = point["value"] if "value" in point else point["doublons"]
            if (
                any(
                    not math.isfinite(number)
                    for number in (value, point["trotter_reference"], point["time"])
                )
                or abs(value - point["trotter_reference"]) > 3e-9
                or point["time"] <= previous_time
                or point["terms"] < 1
            ):
                raise ValueError("invalid or unverified physics curve")
            if "exact_hamiltonian" in point and not math.isfinite(point["exact_hamiltonian"]):
                raise ValueError("nonfinite exact reference")
            previous_time = point["time"]
        probe = case.get("revival")
        if probe is not None and (
            any(
                not math.isfinite(probe[field])
                for field in ("time", "doublons", "trotter_reference", "exact_hamiltonian")
            )
            or abs(probe["doublons"] - probe["trotter_reference"]) > 3e-9
        ):
            raise ValueError("invalid or unverified revival probe")
    return records[0]["metadata"], cases


def label(case: dict[str, Any]) -> str:
    """Name the simulated physical model and the replication scope."""
    if case["case"] == "free_hubbard":
        return f"{case['rows']} x {case['columns']} free Hubbard, D={case['doublons_initial']}, factorized"
    if case["case"] == "interacting_hubbard_reduced":
        return f"{case['rows']} x {case['columns']} interacting Hubbard, U={case['U']:g}"
    return "3-qudit Weyl clock control"


def report(metadata: dict[str, Any], cases: list[dict[str, Any]]) -> str:
    """Separate propagation accuracy, Trotter error and execution time."""
    text = [
        "# Physics validation results",
        "",
        f"Host `{metadata['host']}` with {metadata['physical_cores']} physical cores.",
        f"CPU model `{metadata['cpuinfo']}`.",
        "",
        "Times are one measured trajectory per case, not repeated timing medians.",
        "The public propagation API includes Python input and output conversion.",
        "Reference state updates are outside the propagation clock. Combined setup",
        "includes compiler warmup and reference construction. Readout is timed separately.",
        "",
        "| Case | Workers | Steps | Gates per step | Peak checkpoint terms | Setup s | Propagation s | Readout s | Max error against matched Trotter reference |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for case in cases:
        points = case["records"]
        error = max(
            abs((p["value"] if "value" in p else p["doublons"]) - p["trotter_reference"])
            for p in points
        )
        text.append(
            f"| {label(case)} | {case['workers']} | {len(points) - 1} | {case['gates_per_step']} | {max(p['terms'] for p in points)} | {case['setup_s']:.3f} | {sum(p['propagation_s'] for p in points):.3f} | {sum(p.get('readout_s', 0) for p in points):.3f} | {error:.3e} |"
        )
    text.extend(
        [
            "",
            "## Trotter error",
            "",
            "This error compares the matched dense Trotter result with exact Hamiltonian",
            "evolution. It is separate from the much smaller propagation error above.",
            "",
            "| Case | Max observable difference from exact Hamiltonian evolution |",
            "| --- | --- |",
        ]
    )
    for case in cases:
        if "exact_hamiltonian" in case["records"][0]:
            error = max(
                abs(point["trotter_reference"] - point["exact_hamiltonian"])
                for point in case["records"]
            )
            text.append(f"| {label(case)} | {error:.6f} |")
    text.extend(
        [
            "",
            "## Free revival probes",
            "",
            "The extra probe uses the ordinary time grid up to 6.2 and a partial step to",
            "reach exactly 2 pi. It does not modify the subsequent 0.1 time grid.",
            "",
            "| Initial doublons | Time | Dirac factorized result | Matched Trotter result | Exact Hamiltonian result |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for case in cases:
        probe = case.get("revival")
        if probe is not None:
            text.append(
                f"| {case['doublons_initial']} | {probe['time']:.12f} | {probe['doublons']:.12f} | {probe['trotter_reference']:.12f} | {probe['exact_hamiltonian']:.12f} |"
            )
    text.extend(
        [
            "",
            "## Scope",
            "",
            "The free curves reproduce the revival physics using exact independent-spin",
            "factorization. They use a 36-mode one-body Dirac expansion and reconstruct",
            "the spinful doublon count from single-spin densities. They are not timings",
            "of direct 72-mode two-body observable propagation in the original paper.",
            "The interacting curves use a reduced 2 x 2 torus with unique undirected bonds.",
            "They validate the per-species cutoff against a 36-state fixed-spin reference.",
            "They do not reproduce the paper's interacting 6 x 6 panels.",
            "The Weyl curve is a separate model because the paper contains no Weyl study.",
            "Exact-Hamiltonian curves separate Trotter error from propagation error.",
            "Gate ordering is the sorted lattice edge order followed by its reverse.",
            "No coefficient cutoff is used. Free propagation has weight at most one.",
            "Interacting propagation retains at most two annihilation operators per spin.",
        ]
    )
    return "\n".join(text) + "\n"


def main() -> None:
    """Write a checked summary next to the retained raw curves."""
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata, cases = load(args.input)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report(metadata, cases))


if __name__ == "__main__":
    main()
