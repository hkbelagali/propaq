# Scale benchmark

    <venv>/bin/python benchmarks/scale/bench_compare.py BASELINE_VENV CANDIDATE_VENV [--out PREFIX]

Runs three workloads (Pauli Ising Trotter, Pauli random circuit, Majorana
fermionic circuit) at about 1e6 and 1e7 peak terms, with 1 and 4 threads,
3 repeats. Every run is a separate process. Output: `PREFIX.md` and `PREFIX.json`
with median and min wall time, peak terms, peak RSS and candidate/baseline ratios.
A run above `--mem-limit-gb` (default 4) is killed and reported.

`--calibrate-venv VENV` prints the peak terms of the configured cutoffs.
For a quick check use `--sizes 1e6 --repeats 1`.
Sizes of 1e8 terms need more than 4 GB and are not part of the default set.

The compiled action benchmark compares Pauli or Majorana propagation against the
checkout's specialized backend. It checks expectations and live term counts,
excludes compilation and Python input conversion from the timed region, and
alternates measurement order. The default workload uses 10 units and 22 gates.

    PYTHONPATH=. python scripts/memory_guard.py --limit-mib 1200 -- prlimit --as=4294967296 -- env CARGO_BUILD_JOBS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/scale/bench_actions.py --basis majorana --units 65 --out /tmp/actions.json --profile-dir /tmp/action-phases

`--out` records timing samples. `--profile-dir` adds separate, untimed runs with
the backend's phase counters, including scan/absorb time and visited/emitted terms.
Use `--basis pauli` and `--units 10`, `32`, or `65` to compare across key widths.

`bench_actions.py` also accepts `--gates`, `--threads`, and
`--implementation specialized|action|both`. The specialized-only mode can run
against a pre-tracer installation without importing the new API.

To compare an independently built native baseline with compiled actions:

    python benchmarks/scale/compare_actions.py BASELINE_PYTHON CANDIDATE_PYTHON --baseline-ref COMMIT --out /tmp/actions-comparison

Both Python executables must have propaq and its dependencies available. Optional
`--baseline-source` and `--candidate-source` select source checkouts instead of
installed packages; their native extensions must already be built. Use matching
Rust flags and release profiles for both builds. For example, `a8e0cba37` is the
last commit before the prototype tracer was introduced.

The default matrix uses 10 and 65 units, 22 and 28 gates, and one and four workers.
Each case runs three rounds of seven samples per build, alternating build order.
Workers run sequentially, with CPU affinity matching their worker count, a
1500 MiB process-group RSS guard, and a 4 GiB per-process address-space ceiling.
The report includes samples, library hashes, peak RSS, and validated term counts.
Compilation and Python input conversion are excluded from the timed region.

For a comparison against the checkout's specialized path, use the same Python
executable and checkout for both builds. Fresh processes keep the native and
compiled worker pools out of each other's measurements:

    python benchmarks/scale/compare_actions.py PYTHON PYTHON --baseline-source CHECKOUT --candidate-source CHECKOUT --baseline-ref same-backend --units 65 --gates 28 34 --threads 1 4 --out /tmp/actions-matched

Add `--clifford-frame` to either action benchmark to select the checked rotation
adapter for the candidate. The default random angles measure its ordinary
rotation path; they do not measure Clifford deferral speedups. Native wrappers
and this adapter use algebra generated from the same Python IR definitions.
