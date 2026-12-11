"""Isolated-process Dirac comparisons and cross-CPU portable-cache validation."""

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from statistics import median

ARCHIVE = Path('/mnt/gs21/scratch/belagal1/trotter_rerun')
sys.path.insert(0, str(ARCHIVE / 'dirac'))
import dirac_hubbard_scale as dh
from propaq import Circuit
from propaq.compiler.build import build, build_settings, cache_root, import_extension
from propaq.propagators._backend import lower_circuit, to_backend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=('original', 'fast', 'candidate'), default='candidate')
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--threads', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--require-cache-hit', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    basis = dh.DiracSpinD2
    cached_library = cache_root() / 'actions' / basis.ir().digest[:16] / f'propaq_basis_{basis.ir().digest[:16]}.so'
    before = cached_library.stat().st_mtime_ns if args.variant == 'candidate' and cached_library.exists() else None
    start = time.perf_counter()
    if args.variant == 'candidate':
        module = build(basis)
    else:
        folder, digest = (('propaq_cache_dirac_22149873', '203974f83fcb4ee8')
                          if args.variant == 'original' else
                          ('propaq_cache_dirac_22150865', 'ed921e389fcd4d21'))
        path = ARCHIVE / folder / 'actions' / digest / f'propaq_basis_{digest}.so'
        module = import_extension(path, path.stem)
    build_seconds = time.perf_counter() - start
    if args.require_cache_hit:
        assert before is not None and cached_library.stat().st_mtime_ns == before, 'cross-CPU cache miss'
    record = dict(variant=args.variant, host=platform.node(), cpu=next(
        line for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
        affinity=sorted(os.sched_getaffinity(0)), threads=args.threads, steps=args.steps,
        build_seconds=build_seconds, build_settings=json.loads(build_settings()) if args.variant == 'candidate' else None,
        library=module.__file__, sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
    record['cache_hit_required'] = args.require_cache_hit
    record['cache_mtime_before_ns'] = before
    record['cache_mtime_after_ns'] = cached_library.stat().st_mtime_ns if args.variant == 'candidate' and cached_library.exists() else None
    if not args.compile_only:
        observable = to_backend(dh.doublon_observable(basis, 36), module)
        circuit = lower_circuit(Circuit(dh.trotter_step(basis, 6, 6, 1., 1., .1, True) * args.steps),
                                basis, module, 72)
        prop = module.Propagator(truncation={'coefficient': 1e-4}, n_threads=args.threads,
                                 pin_threads=False)
        samples = []
        for repeat in range(args.repeats + 1):
            start = time.perf_counter()
            result = prop.expectation_value(observable, circuit, initial_state=dh.doublon_state([0, 1]))
            if repeat:
                samples.append(time.perf_counter()-start)
        log = args.out.with_suffix('.gates.jsonl')
        logged = module.Propagator(truncation={'coefficient': 1e-4}, n_threads=args.threads,
                                  pin_threads=False, logger=module.Logger(str(log)))
        logged.expectation_value(observable, circuit, initial_state=dh.doublon_state([0, 1]))
        phases = next(event for line in log.read_text().splitlines()
                      if (event := json.loads(line))['event'] == 'engine_phases')
        record.update(seconds=samples, median=median(samples), value=result.expectation_value,
                      final_terms=result.n_terms[-1], peak_terms=max(result.n_terms),
                      term_gates=sum(result.n_terms), phases=phases,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
