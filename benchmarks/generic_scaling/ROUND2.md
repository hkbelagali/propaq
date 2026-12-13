# Generic engine profiling and arena experiments

This campaign measures partition balance and tests changes to shared runtime storage.
No basis implementation, algebra rule, or basis recognition rule changes.

## Measurement status

The 64 core AMR profile `22825766` and comparison `22825856` produced all expected results.
Two comparison submissions returned a Slurm socket timeout but were accepted.
The duplicate comparison job `22825890` was cancelled.
The results were collected from local files without another scheduler query.

The comparison used 64 physical cores on `amr-192`, with an AMD EPYC 7H12 processor.
It used the same frozen inputs, 128 bit keys, complex128 coefficients, and 16 gate circuits as the earlier campaign.
The control preceded and followed the three candidate blocks.
Control medians pool ten samples. Each candidate median uses five samples.

| Basis with 262144 terms | Control ms | Canonical ms | Move ms | Flat ms |
| --- | --- | --- | --- | --- |
| Pauli | 29.934 | 30.908 | 30.655 | 30.877 |
| Majorana | 29.851 | 31.516 | 29.518 | 29.990 |
| Dirac | 467.104 | 473.452 | 464.339 | 512.955 |
| Weyl | 625.057 | 696.045 | 649.542 | 727.184 |

No candidate establishes a reliable speed improvement.
The flat arena regresses Dirac by approximately 10 percent and Weyl by approximately 16 percent.
The three speculative optimizations were removed from production source.
Their patches and frozen build records remain available for review.
All complete output vectors match the control exactly.
The [comparison summary](results/round2-summary-22825856.json) retains samples and medians for both input sizes.

## Partition balance

The timed profile run gives the following measurements at 262144 terms.

| Basis | Row count variation percent | Slowest cumulative scan above mean percent |
| --- | --- | --- |
| Pauli | 1.9 | 42.5 |
| Majorana | 1.4 | 27.9 |
| Dirac | 1.4 | 3.7 |
| Weyl | 1.3 | 5.9 |

Row variation is the population standard deviation divided by the mean across partitions.
The scan column compares the maximum cumulative duration with the mean cumulative duration.
These data come from one timed profile run for each basis.
Warm and output validation runs are retained separately in the [balance data](results/worker-balance-22825766.json).

Hash partitioning distributes rows well in these workloads.
Dirac and Weyl scan durations also have a small spread.
Their results do not support a major row redistribution effort as the next optimization.
Pauli and Majorana have larger timing tails despite similar row counts.
These tails need scheduling, barrier, and memory locality measurements before their cause can be assigned.
These results do not establish balance for growing or aggressively truncated operators.

The AMR hardware counter access check succeeded.
It measured the test command only, not propagation.
There is no propagation instruction or cache miss profile from this campaign.

Development host runs checked complete output vectors with four workers and 32768 terms.
They forced the general action path for Pauli, Majorana, Dirac, and Weyl.
All four candidate outputs matched the control within the existing numerical tolerances.
These runs overlapped compilation and tests. Their timings are unsuitable for speedup claims.

## Diagnostics

`PROPAQ_WORKER_STATS=1` enables partition records on standard error.
Each scan records elapsed nanoseconds, input rows, and emitted branches.
Exchange calls record elapsed nanoseconds separately.
The final records retain each gate sample rather than only a sum across workers.
They identify partitions, which correspond to workers in the pinned one partition per worker configuration.
Fallback scheduling can execute a partition on different workers.

The current candidate also reports initialization, gate execution, and result readout durations.
The earlier frozen control contains partition records but does not contain these coarse run records.
Durations include memory stalls and scheduling delays.
They do not measure useful instructions or isolate a lock wait.
Profiling output adds overhead, so performance comparisons must disable recording.

The analysis script compares row and branch counts, cumulative phase durations, and each gate's scan duration spread.
Use these measurements to distinguish work skew from unequal execution cost.
Hardware counters are also needed before attributing a stall to cache misses, memory bandwidth, or NUMA placement.

## Candidate changes

Four cumulative builds isolate changes to the shared engine.

| Build | Changes |
| --- | --- |
| `control` | Previous optimized engine with partition recording |
| `canonical` | Reuse canonicalization input, output, and arena storage |
| `move` | Also move emitted values when emission invalidates the row handles |
| `flat` | Also store temporary expansion terms in a flat arena with handle ranges |

All changes apply through generic runtime contracts.
Existing fast paths can bypass parts of this machinery.
Thus a generic change need not give the same speedup for every basis or workload.

The canonicalization buffers belong to their partition.
A query resets its arena before use, including after a failed query.
Emission moves values only at the boundary that invalidates the row handles.
The flat arena owns its values and retains allocation capacity between rows.
Callbacks still copy their inputs before a nested callback can grow the arena.
This preserves ownership during reentrant products and adjoints.

Public methods, callback signatures, handle validity, numerical compaction order, and coefficient cutoff behavior are unchanged.
No compiler or LLVM lowering change is required.
The constructor and descriptor factory boundaries remain sufficient.
No additional public construction abstraction is introduced.

The current branch retains the diagnostics and the earlier confirmed engine optimizations.
The `flat` candidate and the intermediate storage changes are archived experiments.

## Reproduction

Use the environment and input preparation described in the first campaign.
Build from the repository root with the same supported Rust and Python tools.

```sh
export RUSTFLAGS='-C target-cpu=znver2'
export CARGO_BUILD_JOBS=4
python -m benchmarks.generic_scaling.build_variants --round2
python -m benchmarks.generic_scaling.build_variants --round2 --verify-only
```

The second command checks source reconstruction against the frozen build records.
The source patches and binary hashes are in [round2](round2/).
The builder restores the current sources after building all four controls.
Do not edit those sources or start another build during this process.

Export the ICER environment script variables described in the first campaign.
Submit the profile and wait for completion before the comparison.

```sh
sbatch --export=ALL benchmarks/generic_scaling/profile.sbatch
sbatch --export=ALL benchmarks/generic_scaling/round2.sbatch
```

The profile uses 64 physical cores and the frozen control.
The comparison disables recording and runs control, canonical, move, flat, then control again.
Each case uses one warm run and five timed samples.
It checks complete output vectors outside timing.

After a profile completes, use its job identifier with the analysis script.
For the submitted profile, the command is as follows.

```sh
python -m benchmarks.generic_scaling.worker_balance --job 22825766
```

## Validation

The archived candidate passes 173 Rust tests, including the integration tests.
Core Clippy passes with warnings treated as errors.
Ruff, mypy, shell syntax, and source reconstruction checks pass for the experiment tools.
New tests cover canonicalization after failure, changing query sizes, and symbolic emissions after arena destruction.
The archived candidate's [full Python validation](results/round2-python-tests.log) passed 1442 tests with 32 skips.
The test run used the development host.
Local profiling checks validated JSON records, row accounting, gate counts, and coarse stage records.
After removing the rejected optimizations, the retained core passes 172 Rust tests and strict Clippy checks.
The retained design keeps the existing arena layout and adds optional partition diagnostics.
Formal STE validation was not available.
