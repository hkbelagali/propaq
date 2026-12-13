"""Compare complete matched AMR campaigns without discarding timing samples."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

Key = tuple[str, str, int, int, int, int]


def load(path: Path) -> tuple[dict[str, Any], dict[Key, dict[str, Any]]]:
    """Load one campaign and reject duplicate case identifiers."""
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    metadata = lines[0]["metadata"]
    cases = {}
    for row in lines[1:]:
        key = tuple(
            row[field] for field in ("basis", "path", "bits", "count_requested", "workers", "gates")
        )
        if key in cases:
            raise ValueError(f"duplicate case in {path}")
        cases[key] = row
    return metadata, cases


def compare(baseline_path: Path, candidate_path: Path) -> str:
    """Check hardware and numerical agreement before presenting rates."""
    old_meta, old = load(baseline_path)
    new_meta, new = load(candidate_path)
    for field in ("host", "affinity", "physical_cores", "cpuinfo"):
        if old_meta[field] != new_meta[field]:
            raise ValueError(f"hardware mismatch for {field}")
    if old.keys() != new.keys():
        raise ValueError("campaigns contain different cases")
    text = [
        "# Paired AMR engine rates",
        "",
        f"Host `{old_meta['host']}` with {old_meta['physical_cores']} physical cores.",
        "",
        "All rows use complex128 and medians of retained wall-time samples.",
        "The capacity denominator uses active worker cores. The reservation is 64 cores.",
        (
            "Pooled source campaigns are listed in each metadata record."
            if "source_campaigns" in old_meta
            else "Baseline and candidate run in this order on the same allocation."
        ),
        "Small differences need repeated interleaved campaigns before attribution.",
        "",
        "| Basis | Path | Bits | Terms | Workers | Baseline ms | Candidate ms | Gain | Updates per worker-second | Worker speedup |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in sorted(old):
        a, b = old[key], new[key]
        if (
            a["term_counts"] != b["term_counts"]
            or a["logical_updates"] != b["logical_updates"]
            or not math.isclose(a["expectation"], b["expectation"], rel_tol=1e-9, abs_tol=1e-8)
        ):
            raise ValueError(f"numerical mismatch for {key}")
        serial_key = key[:4] + (1, key[5])
        serial = new.get(serial_key)
        t_old, t_new = a["wall_s"]["median"], b["wall_s"]["median"]
        speedup = (
            f"{serial['wall_s']['median'] / t_new:.2f}x" if serial is not None else "unmeasured"
        )
        text.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | {t_old * 1000:.3f} | {t_new * 1000:.3f} | {t_old / t_new:.2f}x | {b['rates']['updates_per_worker_second']:.0f} | {speedup} |"
        )
    text.extend(
        [
            "",
            "## Fixed-input general action diagnostic",
            "",
            "These calls use the same initial keys and first generator. They include the shared",
            "arena. They do not replay changing coefficients or provide an exact additive",
            "decomposition of propagation time.",
            "",
            "| Basis | Path | Bits | Terms | Workers | Old branches per row | New branches per row | Action gain |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for key in sorted(old):
        if key[4] != 64:
            continue
        a, b = old[key], new[key]
        text.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | {a['action_branches'] / a['action_evaluations']:.2f} | {b['action_branches'] / b['action_evaluations']:.2f} | {a['action_s']['median'] / b['action_s']['median']:.2f}x |"
        )
    text.extend(
        [
            "",
            "## Destination merge phase at 64 workers",
            "",
            "All routed keys must already exist and all claim clocks must be zero.",
            "These clocks come from separate diagnostic runs. Pooled campaigns use phase medians.",
            "",
            "| Basis | Path | Bits | Terms | Merges per worker-second | Absorb ms |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for key in sorted(new):
        if key[4] != 64:
            continue
        p = new[key]["phases"]
        if p["exchange_hits"] != p["emitted"] or p["claims_s"] != 0:
            raise ValueError(f"case is outside the pure merge regime for {key}")
        merge_rate = p["exchange_hits"] / (64 * p["absorb_s"]) if p["absorb_s"] else 0
        text.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {merge_rate:.0f} | {p['absorb_s'] * 1000:.3f} |"
        )
    return "\n".join(text) + "\n"


def main() -> None:
    """Write a checked comparison of two supplied campaign files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(compare(args.baseline, args.candidate))


if __name__ == "__main__":
    main()
