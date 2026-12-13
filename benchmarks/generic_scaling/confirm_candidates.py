"""Interleave two frozen engines with the same LLVM program and CPU allocation."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from benchmarks.engine_rates.run import BASES, metadata
from benchmarks.generic_scaling.cpu_profile import prepare
from benchmarks.generic_scaling.run import load_native, normalized_terms


def main() -> None:
    """Check fast-path timing variation with alternating runs in one process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    machine = metadata()
    if not machine["host"].startswith("amr-") or machine["physical_cores"] != 64:
        parser.error("confirmation requires 64 physical AMR cores")
    if args.repeats < 2:
        parser.error("at least two repetitions are required")
    base = Path(__file__).resolve().parent
    binaries = {"control": args.control, "candidate": args.candidate}
    modules = {name: load_native(path.resolve()) for name, path in binaries.items()}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "metadata": machine,
                    "arguments": vars(args),
                    "binary_sha256": {
                        name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in binaries.items()
                    },
                },
                default=str,
            )
            + "\n"
        )
        output.flush()
        for name in ("Pauli", "Majorana"):
            with np.load(base / "references" / f"{name}-262144-closed-False.npz") as stored:
                inputs = list(zip(stored["keys"].tolist(), stored["values"].tolist(), strict=True))
            for gates in (129, 1025):
                work = {
                    label: prepare(module, BASES[name], inputs, gates, False, 64)[0]
                    for label, module in modules.items()
                }
                for item in work.values():
                    item.run()
                samples: dict[str, list[float]] = {label: [] for label in work}
                for repeat in range(args.repeats):
                    order = (
                        ("control", "candidate") if repeat % 2 == 0 else ("candidate", "control")
                    )
                    for label in order:
                        result = work[label].run()
                        if set(result["counts"]) != {262144}:
                            raise AssertionError("closed key set changed during confirmation")
                        samples[label].append(result["seconds"])
                expected = normalized_terms(work["control"].run(terms=True)["terms"])
                actual = normalized_terms(work["candidate"].run(terms=True)["terms"])
                np.testing.assert_array_equal(actual[0], expected[0])
                np.testing.assert_allclose(actual[1], expected[1], atol=1e-9, rtol=1e-9)
                row = {
                    "basis": name,
                    "gates": gates,
                    "samples": samples,
                    "medians": {
                        label: statistics.median(values) for label, values in samples.items()
                    },
                    "maximum_error": float(np.max(np.abs(actual[1] - expected[1]))),
                }
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(name, gates, row["medians"], flush=True)
                del work


if __name__ == "__main__":
    main()
