"""Warm ICER comparison with one live propagator pool at a time."""

import gc
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

from propaq_benchmarks.circuit_ir import ProblemIR

from propaq import Circuit, Logger, Majorana, Pauli, Propagator
from propaq.truncation import TruncationPolicy


def main() -> None:
    """Run warmed measurements for the requested build tag."""
    root = Path(__file__).resolve().parent
    experiments = Path(__file__).resolve().parents[3] / "bench/experiments/ising_trotter"
    spec = importlib.util.spec_from_file_location(
        "ising_generic", experiments / "run_propaq_generic.py"
    )
    ising = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ising)
    ising.N_THREADS = 64
    tag = sys.argv[1]
    print(
        json.dumps(
            {"tag": tag, "host": os.uname().nodename, "affinity": sorted(os.sched_getaffinity(0))}
        ),
        flush=True,
    )

    def summary(samples):
        return {"min": min(samples), "median": statistics.median(samples), "samples": samples}

    for basis, observable in [
        (Pauli, ising.pauli_observable),
        (Majorana, ising.majorana_observable),
    ]:
        for label in os.environ.get(
            "GAP_CASES", "3x3_steps10,6x6_steps1,6x6_steps5,6x6_steps18,6x6_steps20"
        ).split(","):
            ir = ProblemIR.load(str(experiments / "circuits" / f"{label}.json"))
            circuit = Circuit.from_qiskit(ir.to_qiskit(), basis=basis)
            obs = observable(ir)
            # Warm compilation and first-use runtime allocation, with no pool retained.
            _result = ising._run(ir, basis, observable)
            small = label not in {"6x6_steps18", "6x6_steps20"}
            totals = []
            for _ in range(9 if small else int(os.environ.get("GAP_WHOLE_REPEATS", "3"))):
                start = time.perf_counter()
                _result = ising._run(ir, basis, observable)
                totals.append(time.perf_counter() - start)
            constructors = []
            for _ in range(5 if small else 1):
                start = time.perf_counter()
                prop = ising.make_propagator(basis)
                constructors.append(time.perf_counter() - start)
                del prop
            prop = ising.make_propagator(basis)
            runtime = []
            for _ in range(9 if small else 3):
                start = time.perf_counter()
                run = prop.expectation_value(obs, circuit, initial_state=0)
                runtime.append(time.perf_counter() - start)
            del prop
            record = {
                "tag": tag,
                "basis": basis.__name__,
                "case": label,
                "whole": summary(totals),
                "constructor": summary(constructors),
                "runtime": summary(runtime),
                "expectation_value": float(run.expectation_value),
                "terms": int(run.n_terms[-1]),
            }
            if not small:
                path = root / f"{tag}-{basis.__name__}-{label}.jsonl"
                path.unlink(missing_ok=True)
                prop = Propagator(
                    basis=basis,
                    truncation=TruncationPolicy(coeff_cutoff=ising.MIN_ABS_COEFF),
                    n_threads=64,
                    logger=Logger(str(path)),
                )
                prop.expectation_value(obs, circuit, initial_state=0)
                del prop
                record["phases"] = [
                    json.loads(line)
                    for line in path.read_text().splitlines()
                    if '"engine_phases"' in line
                ][-1]
            print("RESULT " + json.dumps(record), flush=True)
            gc.collect()


if __name__ == "__main__":
    main()
