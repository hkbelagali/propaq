"""Raw perf fixtures check IBS decoding without hardware or scheduler access."""

import struct
from pathlib import Path

import pytest

from benchmarks.generic_scaling.ibs_samples import decode_sample, summarize

MASK = sum(1 << bit for bit in (16, 0, 1, 2, 3, 6, 9, 7, 8, 10, 14, 15))


def sample(pid: int, mode: int, latency: int, locked: bool = False) -> bytes:
    """Encode the Linux sample field order independently of the decoder."""
    prefix = struct.pack(
        "<QQIIQQQQIIQ", 9, 0x401234, pid, pid + 1, 99, 0xDEADBEEF, 77, 88, 5, 0, 1048576
    )
    memory = (latency << 32) | 0x81 | (0x8000 if locked else 0)
    registers = [1 << 18, 0x401234, (200 << 16) | 10, 0, memory, 0xDEADBEEF, 0]
    raw = struct.pack("<I7Q", 0x7FF, *registers)
    body = prefix + struct.pack("<I", len(raw)) + raw + struct.pack("<QQ", 0, 0)
    return struct.pack("<IHH", 9, mode, len(body) + 8) + body


def test_ibs_filtering_and_latency_use_raw_registers(tmp_path: Path):
    """Ignore other processes and kernel samples while retaining cycle counts."""
    records = b"".join(
        [
            sample(1234, 2, 40),
            sample(1234, 2, 300, True),
            sample(1234, 1, 999),
            sample(4321, 2, 888),
        ]
    )
    header = bytearray(512)
    header[:8] = b"PERFILE2"
    struct.pack_into("<6Q", header, 8, 104, 144, 128, 144, 512, len(records))
    struct.pack_into("<Q", header, 128 + 24, MASK)
    path = tmp_path / "ibs.data"
    path.write_bytes(header + records)
    result = summarize(path, 1234)
    assert result["counts"]["all_process_samples"] == 4
    assert result["counts"]["target_samples_all_modes"] == 3
    assert result["counts"]["target_user_samples"] == 2
    assert result["dc_miss_latency_cycles"] == {
        "samples": 2,
        "mean": 170.0,
        "p50": 40,
        "p95": 300,
        "p99": 300,
    }
    assert result["locked_load_dc_miss_latency_cycles"]["mean"] == 300
    assert result["tag_to_retire_cycles"]["mean"] == 200
    assert result["completion_to_retire_cycles"]["mean"] == 10


def test_missing_raw_data_is_rejected():
    """Reject captures that cannot supply hardware latency fields."""
    with pytest.raises(ValueError, match="raw samples"):
        decode_sample(sample(1234, 2, 40)[8:], 0, MASK & ~(1 << 10))


def test_bad_perf_header_is_rejected(tmp_path: Path):
    """Reject an unrelated file before reading record offsets."""
    path = tmp_path / "wrong.data"
    path.write_bytes(b"bad data")
    with pytest.raises(ValueError, match="perf data"):
        summarize(path, 1234)
