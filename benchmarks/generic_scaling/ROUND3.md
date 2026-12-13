# Generic runtime copy and dispatch experiments

This campaign tests shared engine changes from the [CPU measurements](CPU_REPORT.md).
No basis implementation, algebra formula, or recognition rule changes.

The engine retains direct result construction and bulk key copying.
The parallel iterator dispatch candidate is rejected.

## Runtime results

Job `22839707` on `amr-191` tests stream construction and dispatch.
Job `22839945` on `amr-193` tests stream construction and key copying.
Both comparisons completed all expected cases.
Every complete output vector matches its control exactly.

The second comparison gives the following medians for the retained combination.
Speedup is control time divided by candidate time.

| Basis | Gates | Control ms | Retained ms | Speedup |
| --- | --- | --- | --- | --- |
| Pauli | 16 | 29.320 | 32.377 | 0.906x |
| Majorana | 16 | 31.823 | 35.863 | 0.887x |
| Dirac | 16 | 520.074 | 409.615 | 1.270x |
| Weyl | 16 | 665.124 | 550.582 | 1.208x |
| Pauli | 129 | 93.115 | 96.864 | 0.961x |
| Majorana | 129 | 110.022 | 98.281 | 1.119x |
| Dirac | 129 | 3907.600 | 2801.246 | 1.395x |
| Weyl | 129 | 5387.624 | 4250.250 | 1.268x |

The first comparison independently supports stream construction.
At 129 gates it reduces Dirac from 3611.010 to 2844.514 ms.
It reduces Weyl from 4882.323 to 4147.685 ms.
In the second comparison, bulk copying alone gives 1.129x and 1.124x at 129 gates for Dirac and Weyl.

The dispatch candidate regresses all four bases in both circuit lengths.
At 129 gates its Pauli and Majorana medians are 205.424 and 164.841 ms.
The matching control medians are 102.107 and 103.843 ms.
Combining dispatch with stream construction also loses much of the stream gain.
The production engine therefore retains worker broadcasts and hash ownership.

The [complete comparison summary](results/round3-summary.json) contains all candidates, individual samples, block medians, and ranges.
It does not pool samples from different allocations.

## Hardware and allocation evidence

Job `22840547` on `amr-195` measures control, stream, and retained builds on the same 64 core allocation.
It repeats core, cache, generic stall, and software counter groups.
Each group has two observations per basis and build.
All 96 hardware passes succeed with 100 percent counter scheduling coverage.
The campaign also records exclusive user-cycle samples and separate callback and allocator counts.
Every profile output vector matches its ordinary run exactly.

The measured window starts after the first gate and ends after the last gate.
It excludes initialization, readout, and teardown.
Gate counts adapt to a one second target, with at least 17 total gates.
Thus the variants have different gate counts.
Each measured window contains complete repetitions of the same four gate parameters.
The [original CPU report](CPU_REPORT.md) defines resident term-gates and the counter interpretation.

| Basis | Control instructions per resident term-gate | Retained instructions | Control IPC | Retained IPC | Control gate ms | Retained gate ms |
| --- | --- | --- | --- | --- | --- | --- |
| Pauli | 396 | 393 | 0.715 | 0.739 | 0.765 | 0.710 |
| Majorana | 488 | 493 | 0.928 | 0.884 | 0.752 | 0.731 |
| Dirac | 40120 | 31210 | 1.995 | 2.208 | 28.215 | 20.522 |
| Weyl | 67396 | 59728 | 2.488 | 2.764 | 37.633 | 34.993 |

The retained build removes about 22.2 percent of Dirac instructions and 11.4 percent of Weyl instructions.
Stream construction alone gives 33314 and 61800 instructions respectively.
The hardware evidence therefore supports both retained changes.
The Weyl gate-window speedup is smaller than its primary runtime speedup.
The separate runs do not establish one speedup for every circuit length or recording window.

| Basis | Control cache misses per resident term-gate | Retained cache misses | Control backend stall events per 100 cycles | Retained backend stall events |
| --- | --- | --- | --- | --- |
| Pauli | 1.341 | 1.236 | 80.9 | 79.0 |
| Majorana | 1.294 | 1.313 | 77.3 | 77.6 |
| Dirac | 5.363 | 5.423 | 49.2 | 41.7 |
| Weyl | 6.742 | 6.960 | 53.1 | 51.1 |

The general action cache miss counts do not decrease.
The gain comes with fewer instructions and higher IPC.
The stall events are overlapping hardware events, not removable wall-time fractions.
The generic cache event does not count DRAM traffic alone.
Detailed AMD queue and register events and IBS latency are not repeated in this campaign.

| Basis | Runtime API calls per resident term-gate in both builds | Rust allocations per resident term-gate in both builds |
| --- | --- | --- |
| Dirac | 89.13 | 0.5005 |
| Weyl | 75.07 | 0.5630 |

The retained changes reduce temporary value processing rather than allocation frequency.
Requested byte rates also remain close to the control rates.
Small differences include capacity growth amortized over different gate counts.
The callback counts exclude direct kernel entry points and include no measurement of pure dispatch cost.

SmallVec clone symbols fall from 27.33 to 2.69 percent of sampled user cycles for Dirac.
They fall from 19.12 to 3.05 percent for Weyl.
Inlining and changed helper boundaries can move work between symbol categories.
These sampled percentages must not be interpreted as the fraction of all copies removed.
The instruction and runtime measurements provide the independent evidence of improvement.

The [profile summary](results/round3-profile-summary.json) retains all ratios, allocator counts, and sampled symbol categories.
API dispatch and allocation rates remain candidates for future generic work.

## Fast path timing variation

Pauli and Majorana use no Runtime API callbacks in these workloads, including initialization and readout.
The modified arena operations do not execute on their measured paths.
Their short runtimes show substantial variation across blocks.
One 16 gate Majorana stream block has samples from 176 to 215 ms.
The reverse stream block has a median of 35.6 ms.
No sample is removed from the summaries.

Job `22840661` on `amr-193` alternates control and retained candidate in one process.
It uses the same compiled program and twelve samples per implementation and case.
Both worker pools remain alive. Only one propagates at a time.
This differs from the primary comparison, which uses one pool per process.

| Basis | Gates | Control ms | Retained ms | Speedup |
| --- | --- | --- | --- | --- |
| Pauli | 129 | 160.555 | 136.101 | 1.180x |
| Pauli | 1025 | 840.119 | 894.770 | 0.939x |
| Majorana | 129 | 106.222 | 147.774 | 0.719x |
| Majorana | 1025 | 895.014 | 861.850 | 1.038x |

All confirmation output vectors match exactly.
The timing changes reverse direction between cases.
These measurements do not establish a fast path speedup or a bound on fast path regressions.
In particular, the short-run regressions in the primary table remain part of the evidence.
The retained changes target the measured general action costs.
The [confirmation data](results/round3-confirm-22840661.jsonl) retain every sample.

## Candidates

| Build | Change |
| --- | --- |
| `control` | Engine before this campaign |
| `stream` | Construct scaled results directly and move emissions when row handles expire |
| `dispatch` | Use parallel iterators for scan and exchange instead of worker broadcasts |
| `both` | Combine `stream` and `dispatch` |
| `copy` | Copy key word slices with the bulk-copy constructor |
| `stream-copy` | Combine `stream` and `copy` |

The stream candidate borrows addition and scaling inputs until their new result is complete.
Product and adjoint callbacks still receive owned input keys.
These keys remain valid if a nested callback grows the arena.
After the callback returns, the runtime copies its terms directly into the scaled output.
It does not first clone an expansion and replace its factors.
Gate memo entries retain independent owned values.
Emission moves terms only at the boundary that invalidates row handles.

The copy candidate uses `SmallVec::from_slice` for key words, which have `Copy` semantics.
The generic `SmallVec` clone uses element iteration in the pinned dependency.
The change applies to all key widths. Wide keys retain their heap storage.
Symbolic factors still use their existing clone and arithmetic operations.

The dispatch candidate changes the scan and exchange scheduling only.
Initial loading and other operations retain their existing dispatch.
Parallel iterators can assign a partition to a different worker between phases.

All candidates preserve the runtime ABI, handle contracts, numerical compaction order, and coefficient cutoff behavior.
No new public type or construction interface is needed.
The existing arena constructors, descriptor factory, and injected worker pool remain sufficient.
General SSA lifetime analysis is not part of this change.
Product and adjoint inputs still need independent storage across nested callbacks.

## Method

Each comparison uses 64 physical cores on one AMR node with an AMD EPYC 7H12 processor.
The nodes use shared allocations rather than exclusive reservations.
Each input has 262144 resident terms, 128 bit keys, and complex128 coefficients.
The frozen restart inputs match the earlier campaigns.
The circuits contain either 16 or 129 gates and retain the existing compiler-selected shortcuts.
There is no coefficient cutoff or noise in the timed comparisons.
Clifford deferral is disabled.

Each circuit length has eight blocks in forward and reverse variant order.
Each block has one warm run and three timed samples.
Thus each variant has six samples per basis and circuit length.
The control runs first and last.
Complete output keys and coefficients are checked outside timing against that allocation's control.
The summary keeps each allocation separate.

Timings include native initialization, propagation, result collection, and teardown.
They exclude Python input conversion, JIT compilation, pool construction, and output validation.
Builds use release optimization, ThinLTO, `target-cpu=znver2`, debug information, and frame pointers.
Exact instruction counts can differ from an ordinary release build.
The [frozen build records](round3/control.build.json) contain source and binary hashes.

## Reproduction

Use the supported environment and frozen inputs described in the [first campaign](README.md).
Build from the repository root.
Do not edit the source files or start another build while the variant builder runs.
The builder restores the working sources after the builds.

```sh
export RUSTFLAGS='-C target-cpu=znver2 -C force-frame-pointers=yes'
export CARGO_PROFILE_RELEASE_DEBUG=1
export CARGO_BUILD_JOBS=4
python -m benchmarks.generic_scaling.build_variants --round3
python -m benchmarks.generic_scaling.build_variants --round3 --verify-only
sbatch --export=ALL benchmarks/generic_scaling/round3.sbatch
sbatch --export=ALL benchmarks/generic_scaling/round3.sbatch copy
```

The first comparison tests stream construction and dispatch.
The second tests stream construction and bulk key copying.
Export the ICER environment script variables described in the first campaign before submission.
The result files contain metadata, binary hashes, individual timings, phase times, and complete-vector errors.

Summarize the completed comparisons as follows.

```sh
python -m benchmarks.generic_scaling.summarize_candidates \
    --jobs 22839707 22839945 \
    --output benchmarks/generic_scaling/results/round3-summary.json \
    --profile-job 22840547 \
    --profile-output benchmarks/generic_scaling/results/round3-profile-summary.json
```

The profile uses the ordinary binaries above and separate telemetry builds of the same sources.
Build telemetry libraries with the native adapter's `telemetry` feature.
The profile script names the required ordinary and telemetry libraries explicitly.
It uses the frozen control telemetry library from the original CPU campaign.
The [validation record](results/round3-validation.json) contains their actual binary hashes.

```sh
sbatch --export=ALL benchmarks/generic_scaling/round3_profile.sbatch
sbatch --export=ALL benchmarks/generic_scaling/round3_confirm.sbatch
```

## Validation and limits

The retained core passes 174 tests with default features and 175 with runtime profiling.
Tests cover reusable and aliased handles, numeric and symbolic factors, reentrant arena growth, and inline and wide keys.
The final production extension passes 1442 Python tests with 32 skips.
The independent stream extension also passes 1442 tests with 32 skips.
Both Python runs use the development host and release builds.
No Python library or basis source changes in this campaign.

Strict core Clippy, workspace formatting, and core Rust documentation checks pass.
The benchmark tools pass Ruff and mypy checks.
The frozen candidate sources reconstruct from their archived patches.
The final production code matches the measured combined candidate.
Only test code changed after that candidate was frozen.

The first production extension build also selected the `stub_gen` binary.
That binary failed to link Python symbols with the extension-module feature.
The corrected `--lib` build passes. No build configuration was changed.

The timed inputs are closed key sets at one size and precision.
This campaign does not establish speedups for state growth, aggressive truncation, symbolic propagation, or wide-key workloads.
Tests validate those contracts but do not measure their performance.
The timing variation limits conclusions about small fast path changes.
No result establishes optimal performance or memory bandwidth saturation.
Formal STE validation was unavailable. Authored prose and local links were checked against the project restrictions.
