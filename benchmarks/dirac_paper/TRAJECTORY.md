# Full interacting trajectory attempts

These attempts propagate the total doublon observable directly on the full
6 x 6 periodic Hubbard lattice. The operator has 72 fermionic modes.
There is no Gaussian factorization. The target is 120 steps of size 0.1,
with final time 12 in inverse hopping units. The hopping amplitude is one.

The initial state has two adjacent doublons. Each spin block retains at most
two annihilation operators. This weight projection is exact for the selected
particle sectors. The coefficient cutoff of 0.001 introduces an approximation.
The interaction ratios are `U/t=8` and `U/t=1`.

See the [checkpoint status](FULL_TRAJECTORY_STATUS.md),
[completed scalar points](FULL_TRAJECTORY_STATUS.csv),
[progress plot](trajectory_progress.png) and [PDF plot](trajectory_progress.pdf).
These files are snapshots. A partial gate sequence does not supply a completed
physical time point. The full trajectory has not yet completed.

## Current run without operator checkpoints

Array `22788546` replaces the checkpoint-heavy allocation described below.
Each task requests 64 AMR cores, 64 GiB and 24 hours in `general-long`.
The soft time limit is 85500 seconds. The memory limit remains 48 GiB.
The cases still run sequentially. Dependent job `22788549` refreshes scalar
reports after both cases finish.

The `U/t=8` task resumed generation 330 at completed time 1.1 on `amr-197`.
It writes scalar history and chunk timing to `progress.json`.
It writes no further operator checkpoints. The old checkpoint files remain
at time 1.1. New scalar progress does not provide a new restart state.
The status reader selects `progress.json` when that file exists.

The first two new chunks take about 98 seconds each for propagation.
Their scalar writes take less than 0.2 seconds, compared with about 43 seconds
for the preceding operator checkpoint writes. These are different gates.
They verify removal of the save cost but do not establish a matched speedup.

The frozen source is now under
`benchmarks/engine_rates/snapshots/interacting-run-no-checkpoints`.
The numerical source and native extension match the old checkpoint hashes.
The persistence change requires an explicit pin of the reviewed old runner hash
through `TRAJECTORY_RESUME_RUNNER_SHA256`. The new runner records its own
execution metadata separately. Native binary, basis, model and reference hash
checks still apply.

Use the same environment variables described below and set the frozen source
to this new snapshot. Submit the scalar-only mode with this command.

```bash
sbatch benchmarks/dirac_paper/trajectory_run.sbatch
```

## Earlier allocation and runtime accounting

The earlier Slurm array `22782843` requested 64 physical AMR cores
per task. Each task requests 64 GiB and four hours. The Python process checks
a 13500-second soft time limit and a 48-GiB peak memory limit between chunks.
A native call and its checkpoint can extend beyond a soft limit.
The scheduler sends a signal 90 seconds before the hard time limit.

Task zero runs `U/t=8` on `amr-197`, an AMD EPYC 7H12 node.
Task one was canceled before it started. Task zero stopped after a signal at
generation 330 to change the persistence mode. Dependent job `22782948`
refreshed the status Markdown and CSV after this earlier array ended.

The earlier short task `22782740_0` stopped after a signal at generation 116.
The long task resumed that operator midway through step four.
This verifies a native checkpoint restart on the actual 72-mode workload.
Elapsed times in chunk records restart with each allocation.
Use the scheduler records and logs for total allocation time.

Each time step has 360 gates. The runner writes an operator checkpoint every
12 gates. The log reports propagation time and checkpoint time separately.
The latter includes binary serialization, file synchronization and manifest
replacement. It is part of the observed wall time.

Near nine million terms, propagation takes about 76 to 80 seconds per chunk.
Checkpoint writing takes about 42 seconds. Peak memory is about 20 GiB there.
These are measurements from one part of one attempt, not a scaling bound.

## Checkpoint contract

Each case directory contains these files.

| File | Purpose |
| --- | --- |
| `checkpoint.json` | Current committed manifest and all scalar history |
| `previous.json` | Previous committed manifest |
| `operator-*.bin` | Latest two full native operator states |
| `reference.json` | Complete independent reference curve |
| `progress.json` | Scalar progress without a resumable operator |
| `attempt.lock` | Exclusive lock against concurrent writers |
| `failure.json` | Exception details if an attempt fails |

The runner writes and synchronizes a temporary operator file before its atomic
replacement. It then replaces the manifests. Only the latest two full operator
states remain. All committed scalar points and chunk records remain in the
manifest. The large binary files stay on the shared filesystem and are ignored
by Git.

Resume requires identical physical settings, basis source, native binary and
trajectory source hashes. Resource limits can change. The attempts use the
frozen source under `benchmarks/engine_rates/snapshots/interacting-trajectory`.
Do not replace that source or its extension during these attempts.

Set `PROPAQ_ENV_SCRIPT`, `PROPAQ_VENV_ACTIVATE`, `PROPAQ_REPO_ROOT` and
`ENGINE_TRAJECTORY_SOURCE` to the existing environment, project and frozen
source before submission. Submit from the project root.

```bash
sbatch benchmarks/dirac_paper/trajectory.sbatch
```

The script resumes existing case directories. Do not submit a second attempt
while the same case is active. Refresh the lightweight report without loading
the operator binaries.

```bash
python -m benchmarks.dirac_paper.status \
  benchmarks/dirac_paper/full-u8-eps1e-3 \
  benchmarks/dirac_paper/full-u1-eps1e-3 \
  --output benchmarks/dirac_paper/FULL_TRAJECTORY_STATUS.md
```

The separate plot command requires Matplotlib.

```bash
python -m benchmarks.dirac_paper.checkpoint_plot \
  benchmarks/dirac_paper/full-u8-eps1e-3 \
  benchmarks/dirac_paper/full-u1-eps1e-3 \
  --prefix benchmarks/dirac_paper/trajectory_progress
```

## Reference and verification

The independent fixed-spin reference has 396900 states. It applies the same
Trotter gates to occupation states with independently computed fermionic signs.
The reference covers the full time grid before operator propagation starts.
Its discrepancy measures coefficient truncation and numerical error.
It does not measure the difference from continuous-time Hamiltonian evolution.

The native output collector now transfers unique engine rows directly.
Previously it inserted each output row through a linear duplicate search.
That made collection quadratic in the number of output terms.
The distributed store already guarantees unique keys and the selected storage
dtype. The change preserves those invariants and public insertion semantics.
The trajectory keeps operators in native storage between chunks.

Ten focused tests pass. They compare the reference against independent dense
2 x 2 gates and compare resumed propagation against uninterrupted propagation.
They cover zero and nonzero coefficient cutoffs, native output dtypes,
checkpoint retention and 72-mode serialization. Two tests also verify scalar-only
results, unchanged existing operators and explicit runner migration checks.
Before the scalar-only change, the Python suite reported 1420 passed and 32 skipped.
The Rust workspace and documentation tests report 308 passed.
Strict Clippy, Rustdoc and focused type checks also pass.

The design retains the existing basis compiler and native propagator.
The private configuration record and reference state own the new runner state.
No new public backend or construction interface is required.
The scalar-only option changes persistence. It retains the numerical settings
and results in the focused comparisons. Gate timings across the two allocations
must still account for their different positions in the trajectory.
