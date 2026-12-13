# Generic engine CPU measurements

The measurements identify substantial costs in shared engine code.
Dirac and Weyl spend much of their sampled execution on temporary values and runtime arena operations.
Pauli and Majorana spend substantial execution time on queues, scheduling, and storage access.
These results do not establish an optimal engine.
The [candidate experiments](ROUND3.md) test changes to the measured copy and dispatch costs.

## Hardware and method

The counter and stack campaign used job `22828460` on `amr-191`.
The memory supplement used job `22829127` on `amr-190`.
Each job used 64 physical cores on one AMD EPYC 7H12 node.
Both nodes ran Linux `5.15.0-198-generic` with perf `5.15.216`.
The jobs used no GPU or exclusive node reservation.
The recorded affinity contains the allocated physical cores.

Each operator has 262144 resident terms with 128 bit keys and complex128 coefficients.
The inputs are the frozen restart operators from the [first campaign](README.md).
The circuit acts on a closed key set. Every recorded term count remains 262144.
There is no noise or coefficient cutoff, and Clifford deferral is disabled.
The normal paths retain their existing compiler-selected shortcuts.

The profiler uses the production generic run loop and its existing gate hook.
It enables perf after the first gate and disables perf immediately after the last gate.
Thus counters exclude Python startup, JIT compilation, input conversion, operator initialization, readout, and teardown.
The code and pool are warmed before recording.
Each measured run still creates its own operator state.
Capacity growth after the first gate remains part of the measurement.

Pauli uses 3220 measured gates, Majorana 2888, and Dirac and Weyl 128 each.
Longer circuits give short kernels enough recording time.
The same four rotation parameters repeat throughout each circuit.
All gates use the same shared engine implementations as ordinary propagation.

Counters, stack samples, and instrumented counts use separate runs.
Hardware counters are attached to the process after its worker pool exists.
Every supported counter reports 100 percent scheduling coverage.
Each production counter group has two observations. The forced-general controls have one observation per group.
There are 12 supported event groups, including branch, cache, TLB, software, and AMD resource stall events.

The native profile build uses release optimization, ThinLTO, `target-cpu=znver2`, debug information, and frame pointers.
The stack sampler uses user cycles at 99 Hz with 4096 byte DWARF stack captures.
The [build record](results/cpu-build.json) contains binary and source hashes.
No basis implementation or algebra recognition rule changed.

## Instructions, caches, and stalls

An instruction count includes all selected threads in the measured window.
IPC is retired user instructions divided by user cycles.
MPKI means misses per 1000 retired user instructions.
Each ratio uses instructions or cycles from the same counter pass.

A resident term-gate is one resident term and one measured gate.
This logical unit includes terms omitted by row-selection shortcuts.
It does not imply equal mathematical work across bases.

| Basis | Window time per gate ms | Instructions per resident term-gate | IPC | Generic cache MPKI | L1 data MPKI | Data TLB MPKI |
| --- | --- | --- | --- | --- | --- | --- |
| Pauli | 0.878 | 415 | 0.629 | 3.639 | 15.858 | 0.536 |
| Majorana | 0.902 | 510 | 0.782 | 2.989 | 12.444 | 0.319 |
| Dirac | 27.034 | 40099 | 2.011 | 0.131 | 1.801 | 0.010 |
| Weyl | 36.935 | 67373 | 2.493 | 0.105 | 1.272 | 0.007 |

Gate time is the median measured window time divided by its gate count.
Counter ratios use the median of the observed ratios.
It is not the complete public propagation time.
Generic cache misses use the kernel's `cache-misses` event.
They must not be interpreted as a count of DRAM accesses.
The separate AMD combined instruction/data L2 miss event gives 3.631, 3.013, 0.129, and 0.103 MPKI respectively.

| Basis | Branch MPKI | Instruction cache MPKI | Backend stall events per 100 cycles | Store queue stall events per 100 cycles | Integer register stall events per 100 cycles |
| --- | --- | --- | --- | --- | --- |
| Pauli | 3.767 | 0.030 | 81.6 | 25.1 | 31.5 |
| Majorana | 3.095 | 0.031 | 79.7 | 23.1 | 29.3 |
| Dirac | 0.467 | 0.043 | 49.0 | 25.2 | 1.46 |
| Weyl | 0.399 | 0.097 | 53.3 | 15.9 | 1.36 |

The generic frontend stall event is below 1.1 events per 100 cycles in all four cases.
AMD fetch-stall-any counts also include backpressure.
Their high counts must not be read as instruction-cache starvation.
Stall events overlap and have different definitions. Do not add these ratios or treat them as removable runtime fractions.
In particular, the backend stall event does not isolate stalls caused by DRAM.

Average active CPU counts are 57.4, 61.7, 61.5, and 60.6 respectively.
The software pass records approximately 47580, 39793, 4147, and 5004 context switches per second.
All production software passes report zero CPU migrations and zero major page faults.
The two Dirac software passes include minor page faults. These are not disk page faults.
All raw values, including minor faults and additional stall events, are in the [summary data](results/cpu-summary-22828460.json).

## Sampled execution cost

![Sampled execution cost](results/cpu-costs-22828460.png)

The chart groups exclusive symbol rows from perf report.
Inlined callgraph rows are excluded from the totals.
These are shares of sampled user cycles, not shares of wall time.

| Basis | Scan and selection percent | Storage and routing percent | Queues and scheduling percent | Runtime algebra and arena percent | Temporary values percent | Generated LLVM percent |
| --- | --- | --- | --- | --- | --- | --- |
| Pauli | 34.89 | 23.52 | 34.67 | 0.00 | 0.00 | 1.57 |
| Majorana | 33.66 | 31.92 | 26.87 | 0.00 | 0.00 | 1.95 |
| Dirac | 0.00 | 1.68 | 1.31 | 41.88 | 37.48 | 9.46 |
| Weyl | 0.00 | 1.36 | 0.75 | 29.59 | 27.39 | 31.85 |

The remaining shares include bulk copies, comparisons, allocation helpers, and smaller symbols.
The complete categories and top symbols are retained in the summary.
The runtime algebra category includes useful coefficient arithmetic and compaction.
It is not a measurement of pure function-call overhead.

For Dirac, the leading exclusive symbols include key cloning at 14.47 percent and expansion cloning at 12.84 percent.
`push_expansion` accounts for 13.69 percent and `api_expansion_scale` for 9.92 percent.
For Weyl, key and expansion cloning together account for 20.12 percent.
Dirac and Weyl therefore have clear temporary value handling costs despite balanced row counts.

For Pauli and Majorana, crossbeam epoch and Rayon symbols account for 34.67 and 26.87 percent respectively.
This is shared queue and scheduling work. It is separate from unequal row distribution.
The earlier [balance measurements](ROUND2.md) show small row-count variation.
These profiles support investigating queue bookkeeping and repeated phase handoffs.
They do not support changing hash partitioning solely to equalize row counts.

## Runtime callbacks and allocation

The optional `runtime-profiling` core feature counts callback entries in thread-local storage.
These counts cover Runtime API entries, rather than direct action, sign, fold, or query entry points.
Zero Runtime API calls therefore does not mean that all foreign function calls are absent.
The benchmark telemetry build separately counts Rust allocator calls and requested sizes.
The ordinary core build contains no callback counters.

| Basis | Runtime API calls per resident term-gate | Rust allocations per resident term-gate | Requested bytes per resident term-gate | SmallVec cloning sampled cycles percent |
| --- | --- | --- | --- | --- |
| Pauli | 0.00 | 0.0000114 | 0.034 | 0.00 |
| Majorana | 0.00 | 0.0000114 | 0.032 | 0.00 |
| Dirac | 89.13 | 0.5005 | 265.8 | 27.31 |
| Weyl | 75.07 | 0.5630 | 740.4 | 20.12 |

Requested bytes include fresh allocations and requested reallocation sizes.
They do not measure live memory, DRAM traffic, or bandwidth.
The counts cover the Rust benchmark module and its core and Rayon dependencies.
They do not count CPython or JIT compiler allocations.
Those phases are outside the recording window.

The Dirac gate window makes approximately 2.99 billion Runtime API calls and 16.79 million Rust allocation calls.
It requests approximately 8.92 GB through allocation and reallocation.
The Weyl window makes approximately 2.52 billion Runtime API calls and 18.89 million Rust allocation calls.
It requests approximately 24.84 GB.
These are cumulative request volumes across all 64 workers, not resident memory requirements.
Generated product and adjoint callbacks are counted separately from the Runtime API total.

Counting perturbs execution. The recorded telemetry-to-baseline timing ratios are about 1.08 for Dirac and 1.11 for Weyl.
The fast paths show larger relative timing variation despite zero Runtime API calls.
These ratios also contain run variation and code-layout effects. They are not exact instrumentation overhead estimates.
No telemetry timing is used for the hardware counter table or speedup claims.

Pure indirect-call dispatch cost is not isolated by this experiment.
The measurements give callback frequency and CPU cost in the callback implementations and their helpers.
Removing a callback would not remove the required mathematical work automatically.

## Forced-general controls

Pauli and Majorana were also measured with their existing shortcuts disabled.
This uses the general action path without changing any basis definition.

| Basis | Instructions per resident term-gate | IPC | Runtime API calls per resident term-gate | SmallVec cloning sampled cycles percent |
| --- | --- | --- | --- | --- |
| Pauli | 2549 | 1.362 | 6.50 | 16.72 |
| Majorana | 2683 | 1.409 | 6.50 | 16.67 |

These controls confirm that temporary value costs are shared runtime costs.
Dirac and Weyl also require substantially more expansion work than these controls.
Thus equal term counts are not equal instruction workloads.
The general control samples are in `results/cpu-general-22828460.jsonl`.

## Memory latency

Per-process IBS attachment failed on this kernel.
The supplement instead records IBS only on the allocated CPU set.
The decoder retains only the target PID and user-mode samples.
It rejects samples with invalid instruction pointers.

The standard memory report shows N/A for these captures.
The kernel records raw IBS registers, from which the decoder reads conditional data-cache miss latency.
The [Linux 5.15 IBS driver](https://github.com/torvalds/linux/blob/v5.15/arch/x86/events/amd/ibs.c) defines the recording layout.
The [IBS register definitions](https://github.com/torvalds/linux/blob/v5.15/arch/x86/include/asm/amd-ibs.h) define the load, miss, lock, and latency fields.

| Basis | User-mode samples | Sampled load misses | Miss latency median cycles | Miss latency p95 cycles | Locked load-miss samples | Locked miss median cycles |
| --- | --- | --- | --- | --- | --- | --- |
| Pauli | 105583 | 1413 | 236 | 1959 | 611 | 598 |
| Majorana | 123535 | 1443 | 378 | 1905 | 659 | 652 |
| Dirac | 170787 | 266 | 13 | 797 | 22 | 751 |
| Weyl | 180664 | 258 | 13 | 752 | 10 | 733 |

These latency distributions are conditional on sampled load misses.
They do not describe all loads or measure a DRAM-only penalty.
Sample fractions are not substituted for hardware miss rates.
The small locked-sample counts for Dirac and Weyl do not support precise tail comparisons.
The captures contain no lost-sample records.

The lower miss frequency and short miss medians for Dirac and Weyl agree with their instruction-heavy runtime profiles.
The fast paths show costly misses and locked accesses alongside queue and epoch work.
These observations support investigating cache coherence and atomic bookkeeping.
They do not establish node memory-bandwidth saturation.

The decoder also exports tag-to-retire and completion-to-retire cycle distributions.
Each production PID sample count agrees exactly with an independent `perf script` count.
The raw-decoder tests cover register extraction, PID filtering, user-mode filtering, and malformed inputs.
The individual latency files are named `results/ibs-production-BASIS-22829127.json`.

## Priorities from the measurements

For the general action path, first target key and expansion copies and intermediate value materialization.
Investigate generic SSA use counts or ownership-aware lowering that can avoid copying values whose handles are no longer used.
Also assess bounded numeric expansions lowered directly to LLVM values through generic IR properties.
Any change must preserve handle validity, reentrant callbacks, addition order, and symbolic behavior.
The earlier flat-arena experiment did not remove these copies and regressed runtime.
Its rejection remains valid.

For the existing fast paths, investigate queue and epoch bookkeeping and the number of phase handoffs.
Measure changes on long gate windows, where initialization does not hide their cost.
Keep storage access and routing in the same profile because they also account for substantial sampled execution.

These are targets for generic engine and compiler work. They require no new basis formulas.
No speedup is predicted from a sampled percentage alone.
The next comparison must verify instruction counts, numerical outputs, and end-to-end runtimes together.

## Limits

This campaign measures one term count, key width, coefficient type, and closed-state circuit family.
It does not cover state growth, aggressive truncation, term-aware noise, symbolic coefficients, or wide keys.
The nodes are shared allocations and CPU placement was not tuned.
The Rust profiling build retains frame pointers. Exact instruction counts can differ from an ordinary release binary.
Hardware stalls can overlap, and CPU samples do not identify every causal dependency.
There is no process-exclusive DRAM bandwidth measurement.
The results therefore do not place the engine within a percentage of optimal performance.

## Reproduction and validation

Use the supported Rust and Python environments described in the first campaign.
Build the ordinary profiler and telemetry library separately from the repository root.

```sh
export RUSTFLAGS='-C target-cpu=znver2 -C force-frame-pointers=yes'
export CARGO_PROFILE_RELEASE_DEBUG=1
export CARGO_BUILD_JOBS=4
cargo build --release --offline --manifest-path benchmarks/generic_scaling/native/Cargo.toml
cp benchmarks/generic_scaling/native/target/release/lib_engine_scaling.so benchmarks/generic_scaling/cpu-profile.so
cargo build --release --offline --features telemetry --manifest-path benchmarks/generic_scaling/native/Cargo.toml
cp benchmarks/generic_scaling/native/target/release/lib_engine_scaling.so benchmarks/generic_scaling/cpu-telemetry.so
profile_job=$(sbatch --parsable --export=ALL benchmarks/generic_scaling/cpu_profile.sbatch)
sbatch --dependency="afterok:$profile_job" --export=ALL benchmarks/generic_scaling/cpu_memory.sbatch
```

Export the environment script variables before submission as described in the first campaign.
Run the memory supplement after the main campaign to avoid overlap between the two allocations.
Do not rebuild or replace the frozen libraries while measurements run.
Monitor local output files and space scheduler queries by at least five minutes.
Do not retry a timed-out submission until its acceptance has been checked.

For these job identifiers, generate the summary and chart as follows.

```sh
python -m benchmarks.generic_scaling.ibs_samples --job 22829127
python -m benchmarks.generic_scaling.summarize_cpu --job 22828460 --memory-job 22829127 \
    --plot benchmarks/generic_scaling/results/cpu-costs-22828460.png
```

Raw perf data, JIT objects, symbol maps, and PMU catalogs are local artifacts under `cpu-artifacts`.
They are ignored by Git. The JSONL records and summary retain counter values and numerical checks.
The JIT symbol maps use retained function addresses and sizes from emitted ELF objects.

Every production, forced-general, and memory case preserves the complete output vector exactly.
The core passes 173 Rust tests with callback profiling enabled.
The IBS decoder passes its three fixture tests and independent perf PID-count checks.
Core and telemetry adapter Clippy checks pass with warnings treated as errors.
Ruff, mypy, and shell syntax checks pass for the measurement tools.
The ordinary core configuration retains its previous numerical behavior.
The existing descriptor factory and gate hook remain the construction and instrumentation boundaries.
Formal STE validation was not available.
