# Generic engine scaling

The [large general-action report](ROUND5.md) describes buffer exchange, bounded action batches, and the 126 million term validation status.

The [numeric LLVM report](ROUND4.md) describes bounded expansion values, automatic strategy selection, and the current runtime ABI.

The [CPU measurement report](CPU_REPORT.md) contains instruction, cache, stall, callback, allocation, and memory latency results.

The [arena experiment report](ROUND2.md) records the rejected storage variants.
The [copy and dispatch report](ROUND3.md) records the follow-up optimization campaign.

The generic engine contains avoidable initialization and allocation costs.
This experiment removes two costs without changes to basis algebra or LLVM generation.
A separate input conversion fix removes a quadratic search in Python binding storage.

## Results

The confirmation used 64 physical CPU cores on one ICER AMR node.
The processor was an AMD EPYC 7H12. The node was `amr-191`.
Each circuit contained 16 rotations. Keys had 128 bits and coefficients used `complex128`.

| Basis | Initial terms | Baseline ms | Optimized ms | Speedup |
| --- | --- | --- | --- | --- |
| Pauli | 262144 | 61.206 | 33.558 | 1.82x |
| Majorana | 262144 | 71.475 | 31.931 | 2.24x |
| Dirac | 262144 | 562.454 | 454.570 | 1.24x |
| Weyl | 262144 | 709.716 | 616.155 | 1.15x |
| Pauli | 1048576 | 247.180 | 106.106 | 2.33x |
| Majorana | 1048576 | 327.641 | 98.553 | 3.32x |

![Measured generic engine runtimes](results/runtime-22824878.png)

The first four rows pool ten samples for each implementation.
Their execution order was baseline, optimized, optimized, baseline. Each block had five samples.
The million term rows use seven samples for each implementation in baseline then optimized order.
These larger rows have less protection against changes in node load.
All cases used one warm run before timing.

Timings include native initialization, propagation, result collection, and teardown.
They exclude basis compilation, Python conversion, pool construction, input preparation, and output validation.
The adapter calls the production `run_at_width` entry point with two words and `u8` position storage.
Clifford deferral is disabled. Worker affinity is enabled.

The smaller cases use frozen outputs from an earlier circuit as their initial operators.
This restarted workload preserves the closed key space and exercises populated stores.
The million term cases use original observables from `benchmarks.engine_rates.run.observable`.
All controls use identical inputs and circuit parameters within each case.
The coefficients are deterministic. The workload does not use a random seed.

Complete sorted output keys and coefficients are checked outside timing.
All 64 worker outputs match the baseline exactly.
Across eight and 64 workers, the maximum coefficient difference is below `3.8e-15`.
The comparison uses absolute and relative tolerances of `1e-9`.
The [summary data](results/summary-22824878.json) retain ranges and sample counts.
The raw JSONL files retain samples, phase times, counters, program fingerprints, and binary hashes.

## Changes and evidence

Large initial operators previously built every partition on the calling thread.
The engine now groups initial terms by their hash owner.
Each owner builds its permanent store on its worker.
Addition order for duplicate keys stays unchanged.
Inputs below 4096 rows and single partition runs retain serial loading.
Temporary staging storage grows in proportion to the number of input rows.
This cost is additional to permanent store memory.

General LLVM actions previously converted each emitted short key into a heap allocated vector.
The engine now retains the existing inline key representation through emission and consumption.
Keys of one or two words need no separate allocation at this boundary.
Wider keys retain their existing heap storage behavior.
Public emission methods still return the same vector representation.

The four control builds isolate these effects. Job `22824736` used 64 workers and five samples.

| Basis with 262144 terms | Baseline ms | Parallel initialization ms | Inline emissions ms | Both ms |
| --- | --- | --- | --- | --- |
| Pauli | 57.013 | 31.850 | 57.740 | 32.094 |
| Majorana | 68.595 | 32.190 | 68.181 | 31.806 |
| Dirac | 558.922 | 514.946 | 503.821 | 458.261 |
| Weyl | 714.703 | 767.016 | 644.395 | 631.961 |

The initialization change explains most of the Pauli and Majorana improvement.
Inline emissions reduce general action cost in the Dirac and Weyl cases.
The Weyl initialization control regressed in this single block.
The repeated confirmation supports the combined change, but does not establish every isolated effect as a gain.

An earlier experiment removed shared timing atomics and combined pool phases.
It did not produce a consistent improvement. Those changes were removed.
That pilot also used `u32` positions instead of production `u8` positions.
Pilot job `22807117` is excluded from all production speedup claims.
Its output operators supplied the frozen restart inputs.

## Input conversion

The Python binding constructor previously searched all stored terms for each dictionary entry.
The public conversion path uses this constructor.
For `N` unique terms, that search made approximately `N * (N - 1) / 2` key comparisons.
The constructor now appends validated entries directly because dictionary keys are unique.
Raw keys have canonical words. Width normalization cannot combine distinct valid keys at a fixed unit count.
Coefficient conversion and insertion order are unchanged.
Incremental mutation still uses the original addition behavior.

Job `22825183` used one physical core on `amr-189` and three samples per size.
It compared production extensions before and after only the constructor change.
Dictionary creation and output checks were outside timing.
Each constructed native sum was checked against the complete input dictionary.

| Terms | Previous constructor ms | New constructor ms | Speedup |
| --- | --- | --- | --- |
| 8192 | 109.422 | 0.443 | 247x |
| 32768 | 1782.855 | 1.789 | 997x |
| 65536 | 7070.878 | 3.664 | 1930x |

The new constructor also processed 1048576 terms in 83.858 ms.
There is no measured baseline at that size.
These gains apply to dictionary conversion alone and must not be multiplied into the core speedups.
Python term creation, dictionary construction, compilation, and propagation add separate costs.
The [input benchmark log](results/ingress-22825183.log) retains all samples.

## Remaining limits

These results do not show an optimal engine.
At 32768 terms, optimized Pauli takes 6.485 ms with eight workers and 7.984 ms with 64 workers.
Pool coordination and work granularity still limit small workloads.
At 262144 terms, Dirac improves from 3182 ms with eight workers to 455 ms with 64 workers.
Weyl improves from 4314 ms to 616 ms. Their actions still have substantial computational cost.
These timings alone do not isolate allocator lock contention, cache misses, or memory bandwidth saturation.

Useful next experiments include fewer pool collectives for small gate workloads and reused routing buffers.
Use hardware counters and allocation profiles before changing synchronization or memory layout.
Streamed input merging and individual term mutations still search native vectors.
The dictionary construction fix does not change those interfaces.

The large initialization gain applies to runs that start with many terms.
It does not establish the same gain for a trajectory that starts with one term.
Wide keys, symbolic coefficients, and long trajectories have not been timed in this campaign.
The correctness tests cover emitted widths of one, two, four, and 64 words.
No basis implementation or algebra recognition rule changed.

## Reproduction

Run commands from the repository root. Use the supported Rust and Python environment.
The Python environment needs the package dependencies and pytest.
Chart generation also needs matplotlib. The native adapter adds no production dependencies.
The control builder needs Git, Cargo, and `patch`.

The baseline is commit `a0470b5f86bfea68b51ade5bda4fc9ea56ca9958`.
The builder applies the two retained patches to that revision.
It restores the working sources after each complete build campaign.
Do not edit the four core files or start another build while it runs.
The patch reconstructions were checked against all four measured source hashes.

```sh
export RUSTFLAGS='-C target-cpu=znver2'
export CARGO_BUILD_JOBS=4
python -m benchmarks.generic_scaling.build_variants
```

Set `PROPAQ_ENV_SCRIPT` to the ICER environment script.
Set `PROPAQ_VENV_ACTIVATE` to the Python environment activation script.
These scripts must provide the same supported Rust and Python tools on the allocated node.
Submit with those variables exported.

```sh
sbatch --export=ALL benchmarks/generic_scaling/amr.sbatch
sbatch --export=ALL benchmarks/generic_scaling/ablate.sbatch
sbatch --export=ALL benchmarks/generic_scaling/confirm.sbatch
```

Wait for each job to finish before submitting the next job.
The first job creates reference operators from the original observables.
The next jobs use those operators as frozen restart inputs.
Newly generated restart inputs can differ in rounding from the archived pilot inputs.
Each campaign compares controls against its own complete output references.
Reference arrays and native binaries are local artifacts and are ignored by Git.
Output files use job identifiers and refuse overwrite.

Generate the summary and chart with the confirmation job identifier.

```sh
python -m benchmarks.generic_scaling.summarize --job 22824878 \
    --plot benchmarks/generic_scaling/results/runtime-22824878.png
```

The production extension is built separately from the timing adapter.
Use an isolated output directory to preserve the installed module during comparisons.

```sh
export CARGO_TARGET_DIR=benchmarks/generic_scaling/production-target
export CARGO_PROFILE_RELEASE_LTO=thin
export CARGO_PROFILE_RELEASE_DEBUG=0
export PYO3_PYTHON="$(command -v python)"
cargo build --locked --offline --release --lib -p propaq --features extension-module
sbatch --export=ALL benchmarks/generic_scaling/validate.sbatch
```

The test loader selects this extension before importing propaq.
The installed extension does not need replacement for validation.

For the input comparison, first build the production extension without the constructor change.
Preserve that library as `production-before-ingress.so` in this benchmark directory.
Then build the changed production extension and submit the input job.

```sh
sbatch --export=ALL benchmarks/generic_scaling/ingress.sbatch
```

## Validation and design

The retained core changes passed 171 Rust tests, including integration tests.
Core, Python binding, and adapter Clippy checks passed with warnings treated as errors.
The production extension passed 1432 Python tests with 32 optional tests skipped before the input conversion change.
The final production extension passed 1442 Python tests with 32 skips.
This final run used the development host after the additional AMR allocation remained pending.
The [final test log](results/validation-final.log) contains the results and warnings.
All performance measurements in this report used AMR nodes.
Ruff and mypy checks passed for the benchmark scripts.
Shell syntax, local links, ASCII text, and restricted documentation punctuation were checked.
Formal STE validation was not available.

The design retains the descriptor factory, existing Rayon pool, owner partitions, and public emission types.
No new public construction abstraction is needed.
The internal emission type expresses ownership until public conversion.
Duplicate addition tests use cancellation sensitive coefficients to detect changed arithmetic order.
Python constructor tests compare bulk and incremental storage across all three coefficient dtypes.
