"""Export counter ratios and sampled CPU cost categories without scaling claims."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, TypedDict


class _SymbolSample(TypedDict):
    """One exclusive symbol row from perf report."""

    percent: float
    dso: str
    symbol: str


def sampled_costs(path: Path) -> dict[str, Any]:
    """Use exclusive symbol rows and keep inlined callgraph rows out of totals."""
    rows: list[_SymbolSample] = []
    if not path.exists():
        return {"available": False}
    for line in path.read_text().splitlines():
        match = re.match(r"^\s*([\d.]+)%\s+(\S+)\s+(.+?)\s+\[.\]\s+(.+)$", line)
        if match:
            percent, _command, dso, symbol = match.groups()
            rows.append({"percent": float(percent), "dso": dso.strip(), "symbol": symbol.strip()})
    categories: dict[str, float] = defaultdict(float)
    for row in rows:
        symbol, dso = row["symbol"], row["dso"]
        if "crossbeam" in symbol or "rayon" in symbol:
            category = "queues_and_scheduling"
        elif "[JIT]" in dso or dso.endswith(".map"):
            category = "generated_code"
        elif "smallvec" in symbol and any(
            word in symbol for word in ["clone", "extend", "drop_glue"]
        ):
            category = "temporary_value_copies_and_drops"
        elif re.match(r"^<?propaq_core::algebra::compiled::", symbol):
            category = "runtime_algebra_and_arena"
        elif re.search(r"malloc|realloc|\bfree\b|alloc::raw_vec|alloc::alloc", symbol):
            category = "allocator"
        elif re.search(r"memcpy|memmove|memset|memcmp|bcmp", symbol):
            category = "bulk_copy_and_comparison"
        elif any(
            word in symbol
            for word in [
                "scan_phase",
                "scan_action",
                "apply_direct_rotation",
                "InvertedIndex",
                "eval_fold",
            ]
        ):
            category = "scan_and_selection"
        elif any(
            word in symbol for word in ["absorb", "OperatorIndex", "operator_index", "Outbox"]
        ):
            category = "storage_and_routing"
        else:
            category = "other"
        categories[category] += row["percent"]
    remainder = 100 - sum(row["percent"] for row in rows)
    categories["other"] += max(0.0, remainder)
    return {
        "available": True,
        "categories_percent": dict(categories),
        "top_symbols": rows[:20],
        "smallvec_clone_percent": sum(
            row["percent"]
            for row in rows
            if "smallvec" in row["symbol"] and "clone" in row["symbol"]
        ),
        "reported_percent": sum(row["percent"] for row in rows),
    }


def summarize(rows: list[dict[str, Any]], artifacts: Path) -> list[dict[str, Any]]:
    """Normalize each counter against instructions or cycles from the same pass."""
    result = []
    for setup in (row for row in rows if row.get("kind") == "setup"):
        basis = setup["basis"]
        selected = [row for row in rows if row.get("basis") == basis]
        baseline = next(row for row in selected if row["kind"] == "baseline")
        hardware = [row for row in selected if row["kind"] == "hardware"]
        counters: dict[str, list[float]] = defaultdict(list)
        ratios: dict[str, list[float]] = defaultdict(list)
        bad = []
        for row in hardware:
            if row["error"]:
                bad.append({"category": row["category"], "error": row["error"]})
                continue
            values = {}
            for event in row["counters"]:
                name = event["event"].removesuffix(":u")
                if event["value"] is None or (event["coverage_percent"] or 0) < 99:
                    bad.append(event)
                    continue
                values[name] = event["value"]
                counters[name].append(event["value"])
            cycles, instructions = values.get("cycles"), values.get("instructions")
            if row["category"] == "core" and cycles and instructions:
                ratios["ipc"].append(instructions / cycles)
                ratios["instructions_per_gate"].append(
                    instructions / row["measurement"]["measured_gates"]
                )
                ratios["cycles_per_gate"].append(cycles / row["measurement"]["measured_gates"])
            for name, value in values.items():
                if instructions and "miss" in name:
                    ratios[name + "_per_1000_instructions"].append(1000 * value / instructions)
                if cycles and any(word in name for word in ["stall", "back_pressure"]):
                    ratios[name + "_per_cycle"].append(value / cycles)
            if row["category"] == "software" and "task-clock" in values:
                ratios["average_active_cpus"].append(
                    values["task-clock"] / 1000 / row["measurement"]["scope_seconds"]
                )
                ratios["context_switches_per_second"].append(
                    values["context-switches"] / row["measurement"]["scope_seconds"]
                )
        counted = next(
            (row for row in selected if row["kind"] == "telemetry" and row["scope"] == "gates"),
            None,
        )
        case = {
            "basis": basis,
            "gates": setup["gates"] - 1,
            "terms": setup["inputs"],
            "gate_seconds": statistics.median(baseline["gate_seconds"]),
            "ratios": {key: statistics.median(values) for key, values in ratios.items()},
            "counter_medians": {key: statistics.median(values) for key, values in counters.items()},
            "bad_counters": bad,
            "samples": sampled_costs(artifacts / basis / "record.report"),
        }
        if counted:
            runs = counted["measurements"]
            calls = [sum(row["callback_counts"][:-2]) for row in runs]
            allocations = [row["allocation_counts"][0] for row in runs]
            volume = [row["allocation_counts"][3] + row["allocation_counts"][4] for row in runs]
            term_gates = setup["inputs"] * (setup["gates"] - 1)
            case["telemetry"] = {
                "runtime_callbacks": statistics.median(calls),
                "callbacks_per_resident_term_gate": statistics.median(calls) / term_gates,
                "allocation_calls": statistics.median(allocations),
                "allocation_calls_per_resident_term_gate": statistics.median(allocations)
                / term_gates,
                "requested_bytes": statistics.median(volume),
                "requested_bytes_per_resident_term_gate": statistics.median(volume) / term_gates,
                "timing_ratio_to_uninstrumented": counted["median_seconds"] / case["gate_seconds"],
                "callback_breakdown": dict(
                    zip(runs[0]["callback_names"], runs[0]["callback_counts"], strict=True)
                ),
            }
        result.append(case)
    return result


def main() -> None:
    """Retain production and forced-general results as separate measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--memory-job")
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--base", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    result = {}
    for mode, name in [("production", "hardware"), ("general", "general")]:
        path = args.base / "results" / f"cpu-{name}-{args.job}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        result[mode] = {
            "metadata": rows[0]["metadata"],
            "cases": summarize(rows, args.base / "cpu-artifacts" / args.job / mode),
        }
    if args.memory_job:
        source = args.base / "results" / f"cpu-memory-{args.memory_job}.jsonl"
        memory_rows = [json.loads(line) for line in source.read_text().splitlines()]
        result["memory"] = {
            "metadata": memory_rows[0]["metadata"],
            "cases": {
                basis: json.loads(
                    (
                        args.base / "results" / f"ibs-production-{basis}-{args.memory_job}.json"
                    ).read_text()
                )
                for basis in ("Pauli", "Majorana", "Dirac", "Weyl")
            },
        }
    output = args.base / "results" / f"cpu-summary-{args.job}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)
    if args.plot:
        import matplotlib.pyplot as plt

        cases = result["production"]["cases"]
        names = [case["basis"] for case in cases]
        categories = [
            ("scan_and_selection", "Scan and selection"),
            ("storage_and_routing", "Storage and routing"),
            ("queues_and_scheduling", "Queues and scheduling"),
            ("runtime_algebra_and_arena", "Runtime algebra and arena"),
            ("temporary_value_copies_and_drops", "Temporary values"),
            ("generated_code", "Generated LLVM"),
            ("bulk_copy_and_comparison", "Copy and comparison"),
            ("allocator", "Allocator"),
            ("other", "Other"),
        ]
        figure, axis = plt.subplots(figsize=(11, 5), layout="constrained")
        left = [0.0] * len(cases)
        colors = plt.get_cmap("tab10").colors
        for index, (key, label) in enumerate(categories):
            widths = [case["samples"]["categories_percent"].get(key, 0.0) for case in cases]
            axis.barh(names, widths, left=left, label=label, color=colors[index])
            left = [a + b for a, b in zip(left, widths, strict=True)]
        axis.set_xlim(0, 100)
        axis.invert_yaxis()
        axis.set_xlabel("Share of sampled user cycles in percent")
        axis.set_title("Generic engine CPU costs on 64 AMR cores")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3, fontsize=9)
        figure.savefig(args.plot, dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    main()
