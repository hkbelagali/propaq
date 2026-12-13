"""Reject incomparable measurements before generating performance claims."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from benchmarks.engine_rates.aggregate import aggregate
from benchmarks.engine_rates.report import compare
from benchmarks.engine_rates.run import rates, summary


def campaign(path: Path, *, host: str = "amr-test", expectation: float = 2.0) -> None:
    """Write a small measurement fixture with a known work count."""
    metadata = {
        "host": host,
        "affinity": list(range(64)),
        "physical_cores": 64,
        "cpuinfo": "test processor",
        "native_sha256": "test native",
        "runner_sha256": "test runner",
    }
    row = {
        "basis": "Transfer",
        "path": "auto",
        "bits": 128,
        "count_requested": 16,
        "workers": 64,
        "gates": 8,
        "logical_updates": 128,
        "term_counts": [16] * 8,
        "expectation": expectation,
        "action_evaluations": 16,
        "action_branches": 32,
        "phases": {
            "event": "engine_phases",
            "emitted": 128,
            "exchange_hits": 128,
            "claims_s": 0.0,
            "absorb_s": 0.25,
        },
        "wall_s": summary([1.0, 2.0, 3.0]),
        "rates": rates(128, 2, 64),
    }
    row["cpu_s"] = copy.deepcopy(row["wall_s"])
    row["action_s"] = copy.deepcopy(row["wall_s"])
    path.write_text(json.dumps({"metadata": metadata}) + "\n" + json.dumps(row) + "\n")


def test_report_rejects_different_hardware_and_observables(tmp_path: Path) -> None:
    """Avoid reporting speed gains from unmatched data."""
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    campaign(old)
    campaign(new, host="another-node")
    with pytest.raises(ValueError, match="hardware mismatch"):
        compare(old, new)
    campaign(new, expectation=3.0)
    with pytest.raises(ValueError, match="numerical mismatch"):
        compare(old, new)
    campaign(new)
    assert "unmeasured" in compare(old, new)


def test_aggregation_rejects_inconsistent_replicates(tmp_path: Path) -> None:
    """Keep numerical changes out of pooled timing samples."""
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    campaign(first)
    campaign(second, expectation=3.0)
    with pytest.raises(ValueError, match="replicate expectation differs"):
        aggregate([first, second], tmp_path / "invalid.jsonl")
    assert not (tmp_path / "invalid.jsonl").exists()
    campaign(second)
    combined = tmp_path / "combined.jsonl"
    aggregate([first, second], combined)
    row = json.loads(combined.read_text().splitlines()[1])
    assert row["wall_s"]["samples"] == [1.0, 2.0, 3.0] * 2
    assert row["rates"]["updates_per_worker_second"] == 1
