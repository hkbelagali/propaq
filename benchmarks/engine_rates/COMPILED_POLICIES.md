# Compiled policy performance validation

Job `22798934` ran on 64 physical cores of `amr-190`, an AMD EPYC 7H12 node.
The workload retains 32768 Pauli terms with 65 units and applies noise at
20 empty layers. Each row uses the same initial coefficients and analytical
final result. Coefficients remain above the common cutoff.

One warm-up precedes three measured repetitions. Setup includes policy binding,
compilation and propagator construction. The first case also pays the initial
basis compilation cost. Measured propagation includes Python term conversion.

| Policy path | Median seconds | Minimum seconds | Maximum seconds | Noise visits per allocated core second |
| --- | --- | --- | --- | --- |
| builtin_weight | 2.2218 | 2.2048 | 2.2802 | 4608.9 |
| compiled_weight | 2.2083 | 2.1610 | 2.2537 | 4637.1 |
| compiled_key | 2.2050 | 2.1369 | 2.2409 | 4644.0 |
| compiled_key_and_cutoff | 2.2095 | 2.1389 | 2.2096 | 4634.6 |

All cases agree with independent exponential-factor results within an absolute
error of `2e-12`. All cases retain the same keys. The medians overlap the
observed sample ranges. This workload shows no measured end-to-end regression
from the compiled weight, term-aware or custom-cutoff paths.

The rates count 655360 noise input visits per propagation. They do not count
emitted branches or final updates. This is a public API measurement with
substantial shared conversion and storage costs. It does not establish an
isolated kernel speedup or optimal thread count.

The [raw samples](compiled-policies-22798934.json) include CPU affinity and the
native binary hash. The [job log](compiled-policies-22798934.log) retains each
reported sample group. The frozen source is under
`benchmarks/engine_rates/snapshots/compiled-policies`.

The compiled policy runner has source SHA256
`7e5d01988caf9a2a9c72707901e47bbd9aa944fb24782486613c87aee9d393a1`.
The installed native binary has SHA256
`045968424834c172bc8e50eebef5a220a8f86ee497e5665d0fe71771e3fd7990`.

Set `PROPAQ_ENV_SCRIPT`, `PROPAQ_VENV_ACTIVATE`, `PROPAQ_REPO_ROOT` and
`ENGINE_POLICY_SOURCE` to the environment and frozen source before submission.

```bash
sbatch benchmarks/engine_rates/compiled_policies.sbatch
```

## Native execution overhead

The earlier public API measurements above include term conversion.
Use `benchmarks.engine_rates.policy_overhead` to time native propagation with
prebuilt inputs and a shared worker pool. It mirrors the public frontend's
weight-bound setting. The corrected AMR measurement is job `22802617`. See the
[native overhead results](POLICY_OVERHEAD.md).
The first launch failed before timing because its frozen package was incomplete.
A subsequent diagnostic run used the raw runner's unbounded default and does
not represent the public Pauli configuration.
