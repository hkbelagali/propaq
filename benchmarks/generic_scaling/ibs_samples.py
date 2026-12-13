"""Decode raw AMD IBS samples when the kernel does not export memory weights."""

from __future__ import annotations

import argparse
import json
import mmap
import struct
from collections import Counter
from pathlib import Path


def latency_summary(values: Counter[int]) -> dict[str, float | int | None]:
    """Summarize observed cycle counts without interpreting sample fractions as rates."""
    count = sum(values.values())
    if not count:
        return {"samples": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    ordered = sorted(values.items())

    def percentile(fraction: float) -> int:
        cumulative = 0
        for value, occurrences in ordered:
            cumulative += occurrences
            if cumulative >= fraction * count:
                return value
        return ordered[-1][0]

    return {
        "samples": count,
        "mean": sum(value * n for value, n in values.items()) / count,
        "p50": percentile(0.5),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
    }


def decode_sample(
    payload: bytes | mmap.mmap, offset: int, mask: int
) -> tuple[int, int, tuple[int, ...]]:
    """Read the perf sample layout and the fixed seven-register IBS Op prefix."""
    # Sample field order follows linux/perf_event.h, rather than bit order.
    for bit in (16, 0):
        if mask & (1 << bit):
            offset += 8
    if not mask & (1 << 1) or not mask & (1 << 10):
        raise ValueError("IBS decoding requires thread identifiers and raw samples")
    if offset + 8 > len(payload):
        raise ValueError("truncated perf thread identifiers")
    pid, tid = struct.unpack_from("<II", payload, offset)
    offset += 8
    for bit in (2, 3, 6, 9, 7, 8):
        if mask & (1 << bit):
            offset += 8
    if mask & ((1 << 4) | (1 << 5)):
        raise ValueError("this decoder does not accept sample read or callchain fields")
    if offset + 4 > len(payload):
        raise ValueError("truncated perf raw sample length")
    size = struct.unpack_from("<I", payload, offset)[0]
    offset += 4
    if size < 60 or offset + size > len(payload):
        raise ValueError("truncated IBS raw sample")
    # Linux 5.15 writes a u32 capability mask followed by the IBS registers.
    registers = struct.unpack_from("<7Q", payload, offset + 4)
    if not registers[0] & (1 << 18):
        raise ValueError("raw sample lacks the IBS Op valid bit")
    return pid, tid, registers


def summarize(path: Path, target_pid: int) -> dict:
    """Filter samples to the target process and user mode before decoding latency."""
    counts: Counter[str] = Counter()
    misses: Counter[int] = Counter()
    locked_misses: Counter[int] = Counter()
    unlocked_misses: Counter[int] = Counter()
    tag_to_retire: Counter[int] = Counter()
    completion_to_retire: Counter[int] = Counter()
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:8] != b"PERFILE2":
            raise ValueError("expected a little endian perf data file")
        attributes, attribute_bytes, start, length = struct.unpack_from("<4Q", data, 24)
        if attribute_bytes < 40 or attributes + 32 > len(data):
            raise ValueError("invalid perf attribute section")
        mask = struct.unpack_from("<Q", data, attributes + 24)[0]
        end = start + length
        if end > len(data):
            raise ValueError("truncated perf data section")
        while start < end:
            kind, mode, size = struct.unpack_from("<IHH", data, start)
            if size < 8 or start + size > end:
                raise ValueError("invalid perf record length")
            if kind == 2 and size >= 24:
                counts["lost_samples_all_cpus"] += struct.unpack_from("<Q", data, start + 16)[0]
            elif kind == 13 and size >= 16:
                counts["hardware_lost_samples_all_cpus"] += struct.unpack_from(
                    "<Q", data, start + 8
                )[0]
            elif kind == 81:
                raise ValueError("compressed perf records are not supported")
            elif kind == 9:
                pid, _tid, registers = decode_sample(data[start + 8 : start + size], 0, mask)
                counts["all_process_samples"] += 1
                if pid == target_pid:
                    counts["target_samples_all_modes"] += 1
                    if mode & 7 == 2:
                        counts["target_user_samples"] += 1
                        op, memory = registers[2], registers[4]
                        if op & (1 << 38):
                            counts["invalid_instruction_pointer"] += 1
                        else:
                            tag_to_retire[(op >> 16) & 0xFFFF] += 1
                            completion_to_retire[op & 0xFFFF] += 1
                            if memory & 1:
                                counts["sampled_loads"] += 1
                                if memory & (1 << 15):
                                    counts["sampled_locked_loads"] += 1
                                if memory & (1 << 7):
                                    counts["sampled_load_dc_misses"] += 1
                                    latency = (memory >> 32) & 0xFFFF
                                    misses[latency] += 1
                                    if memory & (1 << 15):
                                        locked_misses[latency] += 1
                                    else:
                                        unlocked_misses[latency] += 1
                            if memory & 2:
                                counts["sampled_stores"] += 1
            start += size
    return {
        "pid": target_pid,
        "sample_type": mask,
        "counts": dict(counts),
        "dc_miss_latency_cycles": latency_summary(misses),
        "locked_load_dc_miss_latency_cycles": latency_summary(locked_misses),
        "unlocked_load_dc_miss_latency_cycles": latency_summary(unlocked_misses),
        "tag_to_retire_cycles": latency_summary(tag_to_retire),
        "completion_to_retire_cycles": latency_summary(completion_to_retire),
    }


def main() -> None:
    """Export latency distributions for one process in an allocated-core capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job")
    parser.add_argument("--base", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if args.job:
        if args.data is not None or args.pid is not None or args.output is not None:
            parser.error("job mode cannot be combined with individual capture arguments")
        rows = [json.loads(line) for line in (args.base / "results" / f"cpu-memory-{args.job}.jsonl").read_text().splitlines()]
        target = rows[0]["metadata"]["target_pid"]
        captures = [row for row in rows if row.get("kind") == "memory"]
        if not captures or any(row["error"] is not None for row in captures):
            raise ValueError("the memory campaign has missing or failed captures")
        for row in captures:
            basis = row["basis"]
            data = args.base / "cpu-artifacts" / args.job / "memory" / basis / "memory.data"
            output = args.base / "results" / f"ibs-production-{basis}-{args.job}.json"
            output.write_text(json.dumps(summarize(data, target), indent=2) + "\n", encoding="utf-8")
            print(output)
        return
    if args.data is None or args.pid is None or args.output is None:
        parser.error("provide a data file, PID, and output path, or a memory job identifier")
    args.output.write_text(
        json.dumps(summarize(args.data, args.pid), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
