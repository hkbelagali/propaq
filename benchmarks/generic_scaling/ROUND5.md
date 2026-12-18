# Large general-action batches

The retained changes exchange emission buffers and process general actions in batches of 4096 source rows.
They apply to every compiled basis that uses the general action path.
No basis formula, recognition rule, coefficient policy, or runtime ABI changes.

## Original large run

Job `22856434` ran on `acm-071` with 64 workers and an AMD EPYC 7763 processor.
The periodic 6 by 6 Hubbard trajectory used the externally supplied `DiracFastSpinD2` basis.
It retained at most two annihilators per spin species and used a coefficient cutoff of `1e-4`.
The circuit had 20 steps and 7200 gates.
The result had 126396919 terms and an expectation value of 0.6996526966471748.
Wall time was 7599.323 seconds and peak RSS was 58.074 GiB.

The [original profile summary](results/round5/original-profile.json) records source hashes and diagnostics.
Final partition term counts have a coefficient of variation of 0.000729.
Cumulative scan times have a coefficient of variation of 0.0965.
The slowest cumulative scan is about 18.8 percent above the mean.
These counts do not support a large imbalance in the number of rows.
They do not prove the cause of the timing spread.

The late-run cycle profile attributes 4.14 percent of samples to `drain_inline_emitted_into`.
It also shows row reconstruction, memory copies, allocator work, and unresolved kernel samples.
The reclaim phase takes 1897.466 seconds in the original run.
These observations identify memory and temporary-buffer work for investigation.
They do not establish allocator lock contention or DRAM bandwidth saturation.

## Recovered earlier baseline

Job `22150865` ran the earlier engine on `acm-048` with the same EPYC 7763 processor model and 64 workers.
Its live gate log contains 20613 gates.
The first 7200 gates match the recent run's term counts at every gate and end at 126396919 terms.
The external basis files are byte-identical.
Both gate timers surround the phased rotation call, including its engine truncation work.
These are different runs on different nodes with the same CPU model.
They are not a new paired measurement on one allocation.

| Matched live-term range | Earlier aggregate term-gates per second | Recent aggregate term-gates per second |
| --- | --- | --- |
| 3 million to 10 million | 108894743 | 66549587 |
| 30 million to 60 million | 62834761 | 49754141 |
| 80 million to 90 million | 53349321 | 42509893 |

Throughput is the sum of resident input terms divided by the sum of gate times across all 64 workers.
It is not a per-core rate or final output terms divided by total trajectory time.
The earlier peak near 100 million term-gates per second is confirmed.
It occurs at smaller resident term counts than the end of the 126 million term trajectory.

For the matched first 7200 gates, earlier gate time is 5971.441 seconds.
Recent gate time is 7529.626 seconds, about 26.1 percent longer.
Aggregate throughput falls from 56.071 million to 44.468 million term-gates per second over that complete prefix.
The [recovered baseline comparison](results/round5/pre-regression-comparison.json) records the raw log hashes, matched ranges, and counts.
The current control's agreement with the recent profile reproduces the slower engine.
It does not demonstrate recovery of the earlier engine's performance.

## Confirmed shorter comparison

Job `23039628` uses the same node and 64 workers.
The six-step case has 2160 gates and 7390604 final terms.
All six complete runs have the same term count and expectation value of 0.40698584230816637.
Independent tests compare complete output expansions against analytical results.
The large workload comparison checks term counts and expectation values.

The order is control, buffer exchange, bounded batches, bounded batches, buffer exchange, control.
Each process first warms the compiler and runtime with a one-step trajectory.
Each block then records one timed six-step trajectory.
The table gives the median of two samples for each variant.
Times include propagation and readout through the public expectation API.
Compilation and the one-step warm run are outside the clock.
Peak RSS includes warmup and process startup.

| Variant | Median seconds | Speedup over control | Peak RSS range in GiB |
| --- | --- | --- | --- |
| Control | 44.2256 | 1.000x | 4.408 to 4.443 |
| Buffer exchange | 41.1615 | 1.074x | 4.417 to 4.432 |
| Bounded batches and buffer exchange | 26.7666 | 1.652x | 1.943 to 1.954 |

The combined change reduces measured time by about 39.5 percent.
Peak RSS decreases by about 56 percent in this comparison.
The [short comparison summary](results/round5/short-23039628-summary.json) retains every observation and runtime hash.
Two samples per variant do not establish a confidence interval.

## Changes and ownership

Previously, each partition packed all selected source keys before invoking the general action.
It then retained all emitted records before routing them.
The drain operation copied every emitted record into a second vector.
Both vectors retained their allocated capacity.

The drain now clears the previous output and exchanges the two vectors.
This transfers ownership without a copy of the record array.
The action loop now processes 4096 source rows at a time.
Packing, canonicalization, and routing finish for one batch before the next batch starts.
Source order and contribution order remain unchanged.
The existing error flags stop later batches after a failure.

Temporary input-key storage is bounded by the batch size and key width.
Emission storage still depends on the number of branches produced by one batch.
A single unbounded algebra operation can still produce a large expansion.
The selected-row list, routing buffers, resident terms, and reclaim queries remain proportional to their workloads.
This is not a bound on total engine memory.

The workload uses four-word storage keys.
The earlier numeric-lowering campaign used two-word keys and much smaller resident operators.
Wide keys can still allocate within the arena.
The retained change improves the lifetime and working set of these allocations without changing inline key capacity.

The ownership review retains the existing constructors and injected compiled descriptor.
Each worker continues to own its arena and scratch buffers.
The new private batch helper borrows the same gate and routing buffers.
It adds no shared mutable state or lock.
The existing construction and dispatch patterns remain sufficient.

## Validation and integration

The frozen candidate passes 1475 Python tests with 32 skips.
The final focused suite passes 34 tests.
It includes complete-output checks across multiple batches with narrow and wide keys.
It also checks that an invalid later batch raises an error and does not corrupt a subsequent run.
Repeated arena drains check owned key storage and replacement of previous output.
The core passes 176 tests normally and 177 with profiling.
Strict Clippy passes with both feature configurations.
Rust formatting, Rustdoc, Python formatting, and Ruff checks pass.

The local Python 3.12 extension was replaced atomically with the tested candidate.
The [installation record](results/round5/runtime-install.json) identifies the old and new libraries.
The runtime ABI remains `2.22`.
Existing Python processes need a restart to use the new library.
The separate scratch checkout used for the original measurements was not modified.

The [build record](round5/builds.json) records compiler flags and frozen binary hashes.
The isolated [exchange patch](round5/swap.patch) and [combined patch](round5/chunk.patch) retain the measured implementations.
A later comment supplies a narrow type-checker directive for the external benchmark fixture.
The [runner identity record](round5/runner-typing.json) confirms that its executable AST is unchanged.
This comment changes the runner file hash between the short and long campaigns.

## Completed large confirmation

Job `23039628` completed both 20-step trajectories on `acm-071` with 64 workers.
Both results contain 126396919 final terms and an expectation value of 0.6996526966471748.
Term counts agree at every one of the 7200 gates.
The earlier baseline has the same counts at every matched gate.

| Variant | Complete-run seconds | Measured gate seconds | Peak RSS in GiB |
| --- | --- | --- | --- |
| Pre-regression baseline, job 22150865 | Not recorded for this prefix | 5971.441 | Not established for this prefix |
| Regressed control | 7559.426 | 7551.084 | 58.261 |
| Bounded batches and buffer exchange | 3841.848 | 3839.253 | 22.570 |

The fixed runtime is 1.968x faster than the matched regressed control in complete-run time.
Peak RSS falls by 61.3 percent.
It is 1.555x faster than the earlier engine in matched gate time.
Aggregate input throughput over all 7200 gates rises from 44.341 million to 87.211 million term-gates per second.
The earlier baseline gives 56.071 million term-gates per second over the same gates.
These are whole-trajectory rates rather than peak rates at smaller resident term counts.

The [final summary](results/round5/large-23039628-summary.json) records the measurements and artifact checks.
Frozen binary hashes still match the build record.
The runner file hashes differ only through the documented typing comment, with unchanged executable AST.
The final expectation and all gate term counts match exactly.
The complete large output coefficient vectors were not exported or compared.
Analytical and dense-reference tests cover complete smaller outputs.

The large comparison has one complete observation per strategy.
The same-node control and fixed runs establish recovery for this workload.
The historical baseline used a different node with the same CPU model.
These data do not establish performance for every basis, input width, or circuit.
Raw results use the `large-23039628` prefix in the results directory.
The completion marker is `large-23039628.complete.log`.

## Reproduction

Use the supported environment setup from the [scaling guide](README.md).
Set `PROPAQ_ENV_SCRIPT` and `PROPAQ_VENV_ACTIVATE` to that environment.
Set `PROPAQ_LARGE_BASIS_FILE` to the unchanged external `dirac_fast.py` used for the original run.
The expected fixture SHA-256 is `70fbce105220670b0504801f867a7234244b884f82d89d1975aceabf1635358a`.
The runner records the actual fixture hash.

```sh
sbatch --export=ALL benchmarks/generic_scaling/large_trajectory.sbatch
```

The script requests one exclusive `acm-071` node, 64 workers, 160 GiB of memory, and an eight-hour time limit.
It performs the short mirrored comparison before the long pair.
The long pair starts only if the short combined candidate is faster and its checked results agree.

Formal STE validation was unavailable.
Authored prose, punctuation, ASCII text, and local links were checked against the project restrictions.
