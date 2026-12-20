"""Reject comparisons that no longer isolate the matched action workload."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.engine_rates.matched_report import pool, report


def campaign(path: Path) -> list[dict[str, Any]]:
    """Write a small three-variant dataset with declared equal work."""
    metadata = {
        "host": "amr-test",
        "affinity": [0, 1],
        "physical_cores": 2,
        "cpuinfo": "test CPU",
        "native_sha256": "native",
        "runner_sha256": "runner",
        "matched_sha256": "matched",
        "replay_sha256": "replay",
    }
    records: list[dict[str, Any]] = [{"metadata": metadata}]
    for index, variant in enumerate(("real", "arena", "fixed")):
        records.append(
            {
                "basis": "Dirac",
                "path": "auto",
                "variant": variant,
                "bits": 128,
                "count": 8,
                "workers": 2,
                "logical_updates": 64,
                "term_counts": [8] * 8,
                "gate_work": [8] * 8,
                "table_digest": "captured",
                "captured_rows": 32,
                "max_branches": 4,
                "program_fingerprint": "program",
                "expectation": 1.25,
                "wall_s": {"samples": [0.3 - 0.08 * index, 0.31 - 0.08 * index]},
                "cpu_s": {"samples": [0.5 - 0.08 * index, 0.51 - 0.08 * index]},
                "phases": {
                    "visited": 64,
                    "emitted": 96,
                    "declined": 0,
                    "exchange_hits": 96,
                    "terms": 8,
                    "overflow_rows": 0,
                    "inline_positions": 24,
                },
            }
        )
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    return records


def test_pool_retains_all_matched_samples(tmp_path: Path) -> None:
    """Pool repeats and preserve phase diagnostics separately from wall clocks."""
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    campaign(first)
    campaign(second)
    metadata, cases = pool([first, second])
    assert len(cases) == 3
    assert all(len(row["wall_s"]["samples"]) == 4 for row in cases.values())
    assert all(len(row["phase_replicates"]) == 2 for row in cases.values())
    text = report(metadata, cases)
    assert "Dirac" in text
    assert "not a general implementation" in text


@pytest.mark.parametrize(
    "change", ["hardware", "branches", "identity", "expectation", "missing", "samples", "duplicate"]
)
def test_pool_rejects_unmatched_campaigns(tmp_path: Path, change: str) -> None:
    """Do not publish a speed ratio when the control or measurement differs."""
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    records = copy.deepcopy(campaign(first))
    if change == "hardware":
        records[0]["metadata"]["affinity"] = [2, 3]
    elif change == "branches":
        records[2]["phases"]["emitted"] += 1
    elif change == "identity":
        records[2]["table_digest"] = "different"
    elif change == "expectation":
        records[2]["expectation"] += 0.1
    elif change == "missing":
        records.pop()
    elif change == "samples":
        records[2]["wall_s"]["samples"] = [0.2]
    elif change == "duplicate":
        records.append(records[-1])
    second.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    with pytest.raises(ValueError):
        pool([first, second])
