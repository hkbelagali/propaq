"""Retest existing Dirac kernels on one host; reuse cached libraries read-only."""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from statistics import median

SCRATCH = Path('/mnt/gs21/scratch/belagal1/trotter_rerun')
sys.path.insert(0, str(SCRATCH / 'dirac'))
import dirac_hubbard_scale as dh
from propaq import Circuit
from propaq.compiler.build import import_extension
from propaq.compiler.frontend import compile_basis
from propaq.propagators._backend import lower_circuit, to_backend

def main():
    out = Path(sys.argv[1])
    records = []
    def record(value):
        records.append(value)
        print(json.dumps(value), flush=True)
        out.write_text(json.dumps(records, indent=2) + '\n')
    record(dict(event='hardware', host=platform.node(), affinity=sorted(os.sched_getaffinity(0)), threads=32))
    runners = {}
    for name, basis, cache in (
        ('dirac', dh.DiracSpinD2, 'propaq_cache_devnode'),
        ('fast', dh.DiracFastSpinD2, 'propaq_cache_devnode_live'),
    ):
        digest = compile_basis(basis).digest[:16]
        lib = SCRATCH / cache / 'actions' / digest / f'propaq_basis_{digest}.so'
        module = import_extension(lib, f'propaq_basis_{digest}')
        obs = to_backend(dh.doublon_observable(basis, 36), module)
        gates = lower_circuit(Circuit(dh.trotter_step(basis, 6, 6, 1., 1., .1, True)), basis, module, 72)
        prop = module.Propagator(truncation={'coefficient': 1e-4}, n_threads=32, pin_threads=False)
        runners[name] = (prop, obs, gates)
        record(dict(event='library', variant=name, path=str(lib), sha256=hashlib.sha256(lib.read_bytes()).hexdigest()))
    samples = {name: [] for name in runners}
    results = {}
    for repeat in range(4):
        for name in (list(runners) if repeat % 2 else list(runners)[::-1]):
            prop, obs, gates = runners[name]
            start = time.perf_counter()
            res = prop.expectation_value(obs, gates, initial_state=dh.doublon_state([0, 1]))
            seconds = time.perf_counter()-start
            if repeat:
                samples[name].append(seconds)
            results[name] = dict(value=res.expectation_value, terms=res.n_terms[-1], term_gates=sum(res.n_terms))
            record(dict(event='sample', repeat=repeat, variant=name, seconds=seconds, **results[name]))
    assert results['dirac']['terms'] == results['fast']['terms']
    assert abs(results['dirac']['value']-results['fast']['value']) < 1e-12
    record(dict(event='complete', medians={name: median(s) for name, s in samples.items()}))

if __name__ == '__main__':
    main()
