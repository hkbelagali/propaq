"""Profile ICER workloads and retain timing and phase records."""

import cProfile
import importlib.util
import io
import json
import os
import pstats
import sys
import time
from pathlib import Path


def main() -> None:
    """Profile the requested build tag and thread count."""
    tag, threads = sys.argv[1], int(sys.argv[2])
    BENCHMARK_ROOT = Path(
        os.environ.get(
            "PROPAQ_BENCHMARK_ROOT",
            Path(__file__).resolve().parents[3] / "bench",
        )
    )
    E = BENCHMARK_ROOT / "experiments"
    spec = importlib.util.spec_from_file_location("ig", E / "ising_trotter/run_propaq_generic.py")
    ig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ig)
    ig.N_THREADS = threads
    from propaq_benchmarks.circuit_ir import ProblemIR

    import propaq
    from propaq import Circuit, Logger, Majorana, Pauli, Propagator
    from propaq.truncation import TruncationPolicy

    print("propaq", propaq.__file__, flush=True)
    obsf = {"pauli": ig.pauli_observable, "majorana": ig.majorana_observable}
    B = {"pauli": Pauli, "majorana": Majorana}

    def load(label):
        return ProblemIR.load(str(E / "ising_trotter/circuits" / f"{label}.json"))

    print("host", os.uname().nodename, "affinity", sorted(os.sched_getaffinity(0)), flush=True)
    res = {"tag": tag, "threads": threads, "small": {}, "phases": {}}
    # warm both bases at all sizes used (JIT / build caches)
    for label in ("6x6_steps1", "3x3_steps10"):
        for b in ("pauli", "majorana"):
            ig._run(load(label), B[b], obsf[b])
    # 1) breakdown of the benchmark's _run on small circuits
    for label in ("6x6_steps1", "6x6_steps5", "3x3_steps10"):
        ir = load(label)
        for b in ("pauli", "majorana"):
            parts = {
                "from_qiskit": [],
                "observable": [],
                "make_propagator": [],
                "expectation_value": [],
                "total_run": [],
            }
            for _ in range(5):
                t0 = time.perf_counter()
                c = Circuit.from_qiskit(ir.to_qiskit(), basis=B[b])
                t1 = time.perf_counter()
                o = obsf[b](ir)
                t2 = time.perf_counter()
                p = ig.make_propagator(B[b])
                t3 = time.perf_counter()
                r = p.expectation_value(o, c, initial_state=0)
                t4 = time.perf_counter()
                ig._run(ir, B[b], obsf[b])
                t5 = time.perf_counter()
                for k, v in zip(parts, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4), strict=True):
                    parts[k].append(v)
            res["small"][f"{b}/{label}"] = {k: round(min(v) * 1e3, 3) for k, v in parts.items()}
            res["small"][f"{b}/{label}"]["n_gates"] = (
                sum(len(layer) for layer in c.layers) if hasattr(c, "layers") else None
            )
    print("SMALL " + json.dumps(res["small"]), flush=True)
    # 2) cProfile one small run per basis
    prof_txt = {}
    for b in ("pauli", "majorana"):
        ir = load("6x6_steps5")
        pr = cProfile.Profile()
        pr.enable()
        for _ in range(5):
            ig._run(ir, B[b], obsf[b])
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
        prof_txt[b] = s.getvalue()
    # 3) engine phases on a large circuit
    for b in ("pauli", "majorana"):
        for label in ("6x6_steps20",):
            ir = load(label)
            c = Circuit.from_qiskit(ir.to_qiskit(), basis=B[b])
            o = obsf[b](ir)
            ts = []
            for _ in range(3):
                p = Propagator(
                    basis=B[b],
                    truncation=TruncationPolicy(coeff_cutoff=ig.MIN_ABS_COEFF),
                    n_threads=threads,
                )
                t0 = time.perf_counter()
                r = p.expectation_value(o, c, initial_state=0)
                ts.append(time.perf_counter() - t0)
            log = str(Path(__file__).resolve().parent / f"prof_{tag}_{b}_{label}.jsonl")
            if os.path.exists(log):
                os.remove(log)
            Propagator(
                basis=B[b],
                truncation=TruncationPolicy(coeff_cutoff=ig.MIN_ABS_COEFF),
                n_threads=threads,
                logger=Logger(log),
            ).expectation_value(o, c, initial_state=0)
            with open(log, encoding="utf-8") as stream:
                lines = stream.read().splitlines()
            ph = [json.loads(line) for line in lines if '"engine_phases"' in line]
            gates = [json.loads(line) for line in lines if line.startswith('{"event":"gate"')]
            res["phases"][f"{b}/{label}"] = {
                "min_s": round(min(ts), 3),
                "times": [round(t, 3) for t in ts],
                "terms": int(r.n_terms[-1]),
                "expectation_value": float(r.expectation_value),
                "n_gate_events": len(gates),
                "sum_ms_per_gate_s": round(sum(g.get("ms_per_gate", 0) for g in gates) / 1e3, 3),
                "engine_phases": ph[-1] if ph else None,
            }
    print("RESULT " + json.dumps(res), flush=True)
    for b, t in prof_txt.items():
        print(f"===== cProfile {tag} {b} 6x6_steps5 x5 =====\n" + t, flush=True)

    if tag.startswith("updated"):
        import runpy

        runpy.run_path(str(Path(__file__).with_name("micro_bitplanes.py")))["run"]()


if __name__ == "__main__":
    main()
