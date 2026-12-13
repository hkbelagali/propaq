"""Validate and pool matched-work replay campaigns before reporting rates."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

from benchmarks.engine_rates.matched import WORK_FIELDS
from benchmarks.engine_rates.run import rates, summary

Key = tuple[str, str, str, int, int, int]


def load(path: Path) -> tuple[dict[str, Any], dict[Key, dict[str, Any]]]:
    """Reject duplicate configurations rather than discarding raw samples."""
    records = [json.loads(line) for line in path.read_text().splitlines()]
    cases = {}
    for row in records[1:]:
        key = tuple(
            row[field] for field in ("basis", "path", "variant", "bits", "count", "workers")
        )
        if key in cases:
            raise ValueError("duplicate matched case")
        cases[key] = row
    return records[0]["metadata"], cases


def require_same_work(reference: dict[str, Any], row: dict[str, Any]) -> None:
    """Check exhaustive action identity and evolving propagation work."""
    for field in (
        "logical_updates",
        "term_counts",
        "gate_work",
        "table_digest",
        "captured_rows",
        "max_branches",
        "program_fingerprint",
    ):
        if reference[field] != row[field]:
            raise ValueError(f"matched work differs for {field}")
    if any(reference["phases"][field] != row["phases"][field] for field in WORK_FIELDS):
        raise ValueError("matched physical engine work differs")
    if not math.isclose(reference["expectation"], row["expectation"], rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError("matched expectation differs")
    for clock in ("wall_s", "cpu_s"):
        samples = row[clock]["samples"]
        if (
            not samples
            or len(samples) != len(reference[clock]["samples"])
            or any(not math.isfinite(value) or value <= 0 for value in samples)
        ):
            raise ValueError("matched samples must be positive, finite and equally repeated")


def pool(paths: list[Path]) -> tuple[dict[str, Any], dict[Key, dict[str, Any]]]:
    """Require the same hardware, code and work for every process replicate."""
    if not paths:
        raise ValueError("matched reporting requires input campaigns")
    campaigns = [load(path) for path in paths]
    metadata, first = campaigns[0]
    for current, cases in campaigns[1:]:
        for field in (
            "host",
            "affinity",
            "physical_cores",
            "cpuinfo",
            "native_sha256",
            "runner_sha256",
            "matched_sha256",
            "replay_sha256",
        ):
            if current[field] != metadata[field]:
                raise ValueError(f"matched hardware or code differs for {field}")
        if first.keys() != cases.keys():
            raise ValueError("matched campaigns contain different cases")
    combined = {}
    for key, original in first.items():
        rows = [cases[key] for _, cases in campaigns]
        for row in rows:
            require_same_work(original, row)
        result = copy.deepcopy(original)
        for clock in ("wall_s", "cpu_s"):
            result[clock] = summary([sample for row in rows for sample in row[clock]["samples"]])
        result["rates"] = rates(
            result["logical_updates"], result["wall_s"]["median"], result["workers"]
        )
        result["replicates"] = len(rows)
        # Phase clocks are retained per replicate rather than mixed with timed samples.
        result["phase_replicates"] = [row["phases"] for row in rows]
        combined[key] = result
    for key, row in combined.items():
        group = [k for k in combined if k[:2] == key[:2] and k[3:] == key[3:]]
        if {k[2] for k in group} != {"real", "arena", "fixed"}:
            raise ValueError("matched group requires real, arena and fixed variants")
        real_key = key[:2] + ("real",) + key[3:]
        require_same_work(combined[real_key], row)
    metadata = {**metadata, "source_campaigns": [path.name for path in paths]}
    return metadata, combined


def report(metadata: dict[str, Any], cases: dict[Key, dict[str, Any]]) -> str:
    """Describe attainable replay rates without claiming a theoretical floor."""
    text = [
        "# Matched-work action replay",
        "",
        f"Host `{metadata['host']}` with {metadata['physical_cores']} physical cores.",
        f"CPU model `{metadata['cpuinfo']}`.",
        "",
        "Real and replay variants share native inputs, worker pool and row selection.",
        "Both controls reproduce the ordered captured general-ABI branches exactly.",
        "Every source key and gate is checked. Binary real actions retain their native",
        "formula and floating-point evaluation order. Final term counts and expectations",
        "must agree, as must physical visits, routed contributions and merge hits.",
        "Arena replay uses the general callback interface with precomputed branches.",
        "Fixed replay writes those same branches through the fixed-capacity interface.",
        "Both retain the real basis ingestion and readout queries.",
        "",
        "Wall times include native ingestion, eight gates and expectation readout.",
        "They exclude input conversion, capture, table compilation, validation and logging.",
        "Each process alternates variant order using one worker pool. Process replicates",
        "reverse basis and path order. All retained samples are pooled before medians.",
        "",
        "## Full native runtime",
        "",
        "| Basis | Path | Bits | Terms | Workers | Samples | Real ms | Arena replay ms | Fixed replay ms | Real / arena | Real / fixed | Fixed updates per core-second |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    groups = sorted(key for key in cases if key[2] == "real")
    for key in groups:
        real = cases[key]
        arena = cases[key[:2] + ("arena",) + key[3:]]
        fixed = cases[key[:2] + ("fixed",) + key[3:]]
        r, a, f = [row["wall_s"]["median"] for row in (real, arena, fixed)]
        text.append(
            f"| {key[0]} | {key[1]} | {key[3]} | {key[4]} | {key[5]} | {len(real['wall_s']['samples'])} | {r * 1000:.3f} | {a * 1000:.3f} | {f * 1000:.3f} | {r / a:.2f}x | {r / f:.2f}x | {fixed['rates']['updates_per_worker_second']:.0f} |"
        )
    text.extend(
        [
            "",
            "## Process CPU time",
            "",
            "| Basis | Path | Real CPU ms | Arena replay CPU ms | Fixed replay CPU ms |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for key in groups:
        values = [
            cases[key[:2] + (variant,) + key[3:]]["cpu_s"]["median"] * 1000
            for variant in ("real", "arena", "fixed")
        ]
        text.append(
            f"| {key[0]} | {key[1]} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |"
        )
    text.extend(
        [
            "",
            "## Wall-time variation",
            "",
            "The node is shared. Retained ranges show scheduling and system variation.",
            "These ranges are observed samples rather than confidence intervals.",
            "",
            "| Basis | Path | Real min-max ms | Arena min-max ms | Fixed min-max ms |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for key in groups:
        ranges = []
        for variant in ("real", "arena", "fixed"):
            clock = cases[key[:2] + (variant,) + key[3:]]["wall_s"]
            ranges.append(f"{clock['min'] * 1000:.3f}-{clock['max'] * 1000:.3f}")
        text.append(f"| {key[0]} | {key[1]} | {ranges[0]} | {ranges[1]} | {ranges[2]} |")
    text.extend(
        [
            "",
            "## Equal physical work",
            "",
            "These counts must match across all three variants and process replicates.",
            "",
            "| Basis | Path | Logical updates | Visits | Routed contributions | Merge hits | Captured source-gate rows | Capacity |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for key in groups:
        row = cases[key]
        phase = row["phases"]
        text.append(
            f"| {key[0]} | {key[1]} | {row['logical_updates']} | {phase['visited']} | {phase['emitted']} | {phase['exchange_hits']} | {row['captured_rows']} | {row['max_branches']} |"
        )
    text.extend(
        [
            "",
            "## Limits",
            "",
            "Replay is an attainable calibration for this finite closed workload.",
            "It is not a general implementation of any algebra or a theoretical lower bound.",
            "The table is small and warm. Real gate preparation still has a nonzero cost.",
            "Lookup, ABI, batching and cache effects remain in the controls. Runtime ratios",
            "measure ablations. Their differences are not exact additive phase costs.",
            "Binary real actions retain their direct update path while replay follows its",
            "specified ABI. Equal work does not mean equal instructions or memory traffic.",
            "A faster replay establishes remaining opportunity for this work signature,",
            "not a guaranteed production speedup or a universal cross-basis rate.",
        ]
    )
    return "\n".join(text) + "\n"


def main() -> None:
    """Write a validated report and pooled samples without replacing artifacts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    pooled = args.output.with_suffix(".jsonl")
    if args.output.exists() or pooled.exists():
        raise FileExistsError("matched report or pooled output already exists")
    metadata, cases = pool(args.inputs)
    text = report(metadata, cases)
    with pooled.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"metadata": metadata}) + "\n")
        for key in sorted(cases):
            stream.write(json.dumps(cases[key]) + "\n")
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)


if __name__ == "__main__":
    main()
