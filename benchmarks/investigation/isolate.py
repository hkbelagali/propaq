"""Matched-node investigation; no changes to production code.

Run with the benchmark wheel on PYTHONPATH and a writable PROPAQ_CACHE_DIR.
The rotation variant explicitly loads the existing checked adapter, because the
public clifford_frame flag silently selects Compiled when truncation is present.
After changing the default, pass --baseline-action-library to compare the saved
original action library against the production default instead.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench/propaq-benchmarks/src"))
sys.path.insert(0, str(ROOT / "bench/experiments/ising_trotter"))

from propaq import Circuit, Logger, Pauli, PauliCircuit, PauliPropagator, PauliTermSum, Propagator
from propaq.compiler.build import build, import_extension
from propaq.propagators._backend import lower_circuit, to_backend
from propaq.propagators._policies import logger_spec, truncation_spec
from propaq_benchmarks.circuit_ir import ProblemIR
from run_propaq_generic import pauli_observable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline-action-library", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = (args.out / "results.jsonl").open("a", buffering=1)

    def record(event):
        line = json.dumps(event)
        print(line, flush=True)
        output.write(line + "\n")

    record(dict(event="hardware", host=platform.node(), affinity=sorted(os.sched_getaffinity(0)),
                cpu=next(s for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
                threads=args.threads, python=sys.executable))
    modules = {}
    for variant in ("action", "rotation"):
        start = time.perf_counter()
        if args.baseline_action_library:
            library = args.baseline_action_library
            modules[variant] = (
                import_extension(library, library.stem) if variant == "action" else build(Pauli)
            )
        else:
            modules[variant] = build(Pauli, clifford_frame=variant == "rotation")
        record(dict(event="build", variant=variant, seconds=time.perf_counter()-start,
                    library=modules[variant].__file__, sha256=hashlib.sha256(Path(modules[variant].__file__).read_bytes()).hexdigest()))

    if not args.baseline_action_library and hasattr(modules["action"], "raw_character"):
        parser.error("the default is now a rotation; supply --baseline-action-library for an action comparison")

    # Small exact reference, then the reported cutoff workloads at larger sizes.
    for lattice, steps, cutoff in (("3x3", 10, None), ("3x3", 10, 1e-6),
                                    ("6x6", 3, None), ("6x6", 13, 1e-6),
                                    ("6x6", 15, 1e-6), ("6x6", 17, 1e-6)):
        tag = f"{lattice}-{steps}-{cutoff}"
        ir = ProblemIR.load(str(ROOT / f"bench/experiments/ising_trotter/circuits/{lattice}_steps{steps}.json"))
        qc = ir.to_qiskit()
        gc = Circuit.from_qiskit(qc, basis=Pauli)
        obs = pauli_observable(ir)
        policy = None if cutoff is None else {"coefficient": cutoff}
        if args.baseline_action_library:
            public = Propagator(basis=Pauli, truncation=policy, n_threads=args.threads)
            assert public.module is modules["rotation"]
        inputs = {"native": (PauliTermSum.from_sparse_pauli_op(ir.observable.to_sparse_pauli_op()), PauliCircuit.from_qiskit(qc))}
        for name, module in modules.items():
            inputs[name] = (to_backend(obs, module), lower_circuit(gc, Pauli, module, ir.n_qubits))

        def factory(name, log=None):
            options = dict(n_threads=args.threads, pin_threads=False)
            if name == "native":
                return PauliPropagator(truncation=policy, **options, **({"logger": Logger(str(log))} if log else {}))
            module = modules[name]
            return module.Propagator(truncation=truncation_spec(policy, module), **options,
                **({"logger": logger_spec(Logger(str(log)), module)} if log else {}))

        backends = {name: factory(name) for name in inputs}
        samples = {name: [] for name in inputs}
        results = {}
        for repeat in range(args.repeats + 1):
            names = list(inputs)
            names = names[repeat % 3:] + names[:repeat % 3]
            for name in names:
                start = time.perf_counter()
                res = backends[name].expectation_value(*inputs[name], initial_state=0)
                elapsed = time.perf_counter() - start
                if repeat:
                    samples[name].append(elapsed)
                results[name] = dict(value=float(res.expectation_value), terms=int(res.n_terms[-1]), peak=int(max(res.n_terms)))
        for name in inputs:
            log = args.out / f"{tag}-{name}.jsonl"
            start = time.perf_counter()
            factory(name, log).expectation_value(*inputs[name], initial_state=0)
            profiled_seconds = time.perf_counter()-start
            phases = [json.loads(line) for line in log.read_text().splitlines() if json.loads(line).get('event') == 'engine_phases']
            record(dict(event="measurement", workload=tag, variant=name, samples=samples[name],
                        median=median(samples[name]), **results[name], profile_wall=profiled_seconds, phases=phases))
        assert results["native"]["terms"] == results["rotation"]["terms"], results
        assert abs(results["native"]["value"]-results["rotation"]["value"]) < 1e-12, results
        if cutoff is None:
            assert results["native"] == results["action"], results
    record(dict(event="complete"))


if __name__ == "__main__":
    main()
