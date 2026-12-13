"""Measure dictionary conversion separately from propagation on one AMR core."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path


def main() -> None:
    """Time the production constructor with identical unique raw terms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[8192, 32768, 65536])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("propaq._rust_core", args.native.resolve())
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {args.native}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["propaq._rust_core"] = module
    spec.loader.exec_module(module)
    if not platform.node().startswith("amr-") or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("this benchmark requires one allocated AMR CPU")
    with args.output.open("x", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "host": platform.node(),
                    "affinity": sorted(os.sched_getaffinity(0)),
                    "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
                    "job": os.environ.get("SLURM_JOB_ID"),
                }
            )
            + "\n"
        )
        for count in args.counts:
            mapping = {module.Term([key], 64): complex(key / count) for key in range(count)}
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                terms = module.RuntimeTermSum(mapping, bits_per_unit=2)
                samples.append(time.perf_counter() - start)
                assert len(terms) == count
                assert dict(terms.items()) == mapping
                del terms
            row = {"count": count, "samples": samples, "median": statistics.median(samples)}
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
