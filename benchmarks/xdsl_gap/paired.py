"""Alternate reference/final samples using two isolated, warm Python workers."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# The benchmark project and propaq share the suite root.
BENCH = str(ROOT.parents[2] / "bench/propaq-benchmarks/src")


def worker() -> None:
    """Serve benchmark requests with one retained propagator per basis."""
    import importlib.util

    from propaq_benchmarks.circuit_ir import ProblemIR

    from propaq import Circuit, Majorana, Pauli

    experiments = Path(__file__).resolve().parents[3] / "bench/experiments/ising_trotter"
    spec = importlib.util.spec_from_file_location("ising", experiments / "run_propaq_generic.py")
    ising = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ising)
    ising.N_THREADS = 64
    cache = {}
    prop = None
    prop_basis = None
    for line in sys.stdin:
        req = json.loads(line)
        if req["op"] == "quit":
            break
        if req["op"] == "reset":
            prop = None
            print(json.dumps({"ok": True}), flush=True)
            continue
        name, label = req["basis"], req["case"]
        basis = {"Pauli": Pauli, "Majorana": Majorana}[name]
        observable = {"Pauli": ising.pauli_observable, "Majorana": ising.majorana_observable}[name]
        key = name, label
        if key not in cache:
            ir = ProblemIR.load(str(experiments / "circuits" / f"{label}.json"))
            cache[key] = ir, Circuit.from_qiskit(ir.to_qiskit(), basis=basis), observable(ir)
        ir, circuit, obs = cache[key]
        if req["op"] == "phases":
            from propaq import Logger, Propagator
            from propaq.truncation import TruncationPolicy

            prop = None
            path = (
                ROOT
                / f"paired-{os.environ['SLURM_JOB_ID']}-{os.environ['GAP_VARIANT']}-{name}-{label}.jsonl"
            )
            path.unlink(missing_ok=True)
            diagnostic = Propagator(
                basis=basis,
                truncation=TruncationPolicy(coeff_cutoff=ising.MIN_ABS_COEFF),
                n_threads=64,
                logger=Logger(str(path)),
            )
            run = diagnostic.expectation_value(obs, circuit, initial_state=0)
            result = {
                "expectation_value": float(run.expectation_value),
                "n_terms_final": int(run.n_terms[-1]),
                "phases": [
                    json.loads(line)
                    for line in path.read_text().splitlines()
                    if '"engine_phases"' in line
                ][-1],
            }
            del diagnostic
            print(json.dumps(result), flush=True)
            continue
        if req["op"] in ("warm", "whole"):
            prop = None
            start = time.perf_counter()
            result = ising._run(ir, basis, observable)
            elapsed = time.perf_counter() - start
            result = dict(result)
        else:
            if prop is None or prop_basis != name:
                prop = None
                prop = ising.make_propagator(basis)
                prop_basis = name
            start = time.perf_counter()
            run = prop.expectation_value(obs, circuit, initial_state=0)
            elapsed = time.perf_counter() - start
            result = {
                "expectation_value": float(run.expectation_value),
                "n_terms_final": int(run.n_terms[-1]),
            }
        result["seconds"] = elapsed
        print(json.dumps(result), flush=True)


def parent() -> None:
    """Alternate worker samples and validate term counts and expectations."""
    import statistics

    processes = {}

    def request(variant, message):
        # Rayon workers can spin briefly after completing a call. Pause the
        # inactive process so two retained 64-worker pools cannot compete for
        # the same 64 allocated CPUs during a propagation-only sample.
        for other, process in processes.items():
            if other != variant:
                os.kill(process.pid, signal.SIGSTOP)
        p = processes[variant]
        os.kill(p.pid, signal.SIGCONT)
        p.stdin.write(json.dumps(message) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"{variant} exited with {p.poll()}")
        return json.loads(line)

    try:
        for variant, directory in [("candidate", "candidate"), ("final", "stage")]:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT / directory) + os.pathsep + BENCH
            env["GAP_VARIANT"] = variant
            processes[variant] = subprocess.Popen(
                [sys.executable, "-u", "-P", __file__, "--worker"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        for basis in ["Pauli", "Majorana"]:
            for label in ["3x3_steps10", "6x6_steps1", "6x6_steps5", "6x6_steps18", "6x6_steps20"]:
                base = {"basis": basis, "case": label}
                for variant in processes:
                    request(variant, {"op": "reset"})
                    request(variant, dict(base, op="warm"))
                small = label not in ["6x6_steps18", "6x6_steps20"]
                for mode in ["whole", "runtime"] if small else ["runtime"]:
                    samples = {variant: [] for variant in processes}
                    for iteration in range(9 if small else 3):
                        order = (
                            ["candidate", "final"] if iteration % 2 == 0 else ["final", "candidate"]
                        )
                        results = {}
                        for variant in order:
                            result = request(variant, dict(base, op=mode))
                            samples[variant].append(result["seconds"])
                            results[variant] = result
                        assert (
                            results["candidate"]["n_terms_final"]
                            == results["final"]["n_terms_final"]
                        )
                        assert (
                            abs(
                                results["candidate"]["expectation_value"]
                                - results["final"]["expectation_value"]
                            )
                            < 1e-12
                        )
                    record = dict(
                        base,
                        mode=mode,
                        samples=samples,
                        minimum={v: min(s) for v, s in samples.items()},
                        median={v: statistics.median(s) for v, s in samples.items()},
                        terms=results["final"]["n_terms_final"],
                        expectation_error=abs(
                            results["candidate"]["expectation_value"]
                            - results["final"]["expectation_value"]
                        ),
                    )
                    print("RESULT " + json.dumps(record), flush=True)
                if label == "6x6_steps20":
                    phases = {v: request(v, dict(base, op="phases")) for v in processes}
                    for field in ("terms", "visited", "emitted", "declined"):
                        assert (
                            phases["candidate"]["phases"][field] == phases["final"]["phases"][field]
                        ), field
                    print("PHASES " + json.dumps(dict(base, variants=phases)), flush=True)
    finally:
        for p in processes.values():
            if p.poll() is None:
                os.kill(p.pid, signal.SIGCONT)
                p.stdin.write('{"op":"quit"}\n')
                p.stdin.flush()
                p.wait(timeout=30)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        parent()
