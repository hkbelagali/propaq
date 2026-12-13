# Basis-independent engine rates

[Measured results and remaining work](RESULTS.md) describe the completed AMR campaign.
[The general action follow-up](fast_path_gap/RESULTS.md) investigates the remaining
Pauli and Majorana advantage and records the subsequent implementation changes.
[Matched-work replay controls](matched_work/README.md) measure the remaining
action and arena costs with the same physical engine work.
[Physics reproduction and usability](../dirac_paper/README.md) validate free
fermionic revivals, a reduced interacting model and a separate Weyl model.

Use logical term-gate updates per worker-core-second as the headline rate.
For gate $g$, let $N_g$ be the number of live input terms. For a run with
$P$ worker threads and propagation wall time $T$, define

$$
U = \sum_g N_g, \qquad R_U(P) = \frac{U}{P T}.
$$

One logical update is one input term presented to one gate. A term that the
engine can skip still counts. This convention rewards row selection.
The final term count does not measure the work performed during propagation.

The unit has the same definition for every basis. It does not imply that every
basis must have the same rate. Algebra cost, branch count, key width, coefficient
type, merge rate and working set affect the attainable rate. A single rate
cannot remove these costs and also measure the full engine.

Report the following with the headline rate.

- Propagation wall time and process CPU time with all repeat samples
- Logical updates and physical visits
- Routed contributions, exchange hits, declined rows and final term counts
- Scan, absorb and claim phase clocks from a separate diagnostic run
- Key width, sparse key storage bytes, coefficient type and worker count
- Fixed-input general action time and its emitted branch count
- Speedup against one worker on the same workload

The capacity denominator is $P T$, where $P$ is the active worker count.
The Slurm reservation remains 64 physical cores for every case. This rate is
not a billing rate for the whole reservation. Process CPU seconds are a separate
measurement. Phase occupancy records elapsed worker clocks and does not measure
hardware CPU utilization. Sparse key bytes do not measure DRAM traffic.

## Isolation strategy

The synthetic `Transfer` basis emits two positive contributions per row with
weights 0.75 and 0.25. Its key update is XOR. The closed local key set preserves
the coefficient sum. It is a linear transfer control, not a quantum algebra.
It exercises the shared LLVM action arena and engine without substantial algebra.

Pauli and Majorana run with automatic dispatch and with optional binary
shortcuts disabled. The compiler program retains ownership of every function
pointer in both modes. Dirac and the dimension-four Weyl algebra run through
their usual general action path. Weyl uses the conventions in
[`11_custom_basis_qudit_weyl.ipynb`](../../examples/usage/11_custom_basis_qudit_weyl.ipynb).

Each observable is Hermitian and contains a complete four-bit active key space.
Gates act within that space. Hermitian spectator labels make the larger inputs
while keeping the active key space closed. All coefficients use complex128.
The highest site is occupied so that wider keys are exercised. Spectator label
geometry differs between Weyl and the two-bit bases. These inputs match engine
work properties rather than a common physical model.

Timing includes native ingestion into the distributed store, propagation and
expectation readout. It excludes JIT compilation, Python input conversion,
Python output expansion construction, logger overhead and action profiling.
The input and runner are reused after one warm run. The phase diagnostic uses
a separate runner and is not a timed sample.

The private `_profile_action` diagnostic uses the same worker pool and fixed
input keys. It includes the shared scalar and expansion arena and excludes
routing, coefficient updates, merging, pruning and readout. It does not replay
evolving propagation states. Its time cannot be subtracted from propagation
time to obtain an exact engine cost. The diagnostic always uses the general
ABI, including for bases whose normal path has binary shortcuts.

Dense matrix tests establish the local rotation convention independently.
The native benchmark checks repeat stability and agreement between worker
counts. No coefficient cutoff is used. Pruning and growing circuits require
separate campaigns before general conclusions about them.

## Run on ICER

Set `PROPAQ_ENV_SCRIPT` and `PROPAQ_VENV_ACTIVATE` to the shared environment
setup and activation files. Submit from the repository root.

```bash
sbatch benchmarks/engine_rates/amr.sbatch
```

The job requests one AMR node and 64 physical cores. The runner rejects another
hostname or a physical core count other than 64. Each JSON line is flushed so
that completed cases survive interruption. Raw phase logs are kept separately.
Use `--counts`, `--bits`, `--workers`, `--bases`, `--gates` and `--repeats` as
job script arguments to select a campaign. JIT and the native extension must be
built for the target CPU before comparing release rates.

An empirical work model is more useful than an algebra-independent promised
speed. Hardware compute and memory ceilings depend on the work mix as described
by the [NERSC Roofline guide](https://docs.nersc.gov/tools/performance/roofline/).
Use repeated matched controls to set expectations. A basis gap alone does not
establish a generic engine regression.

## Change under test

The numeric action arena previously concatenated intermediate expansions.
Later products distributed over those duplicate keys and exact-zero terms.
This differed from the eager Python expansion, which merges keys after each
operation. The candidate merges numeric keys when it stores an intermediate
expansion. It preserves first-key order and sums each key in encounter order.
It removes only exact zeros. It does not introduce a numerical threshold.
Symbolic expansions retain their existing representation.

Logical input updates remain the same when this change removes redundant
branches. Routed contributions and emitted branches can decrease. Therefore,
contributions per second alone can reward avoidable work and is unsuitable as
the headline engine metric.

The implementation retains the existing arena handle model, callback ownership,
compiler descriptor factory and runtime constructor. A private diagnostic method
uses the existing worker pool. No new public construction abstraction is needed.
The source snapshots isolate compiler introspection from edits in the working
tree. Baseline and candidate native hashes are recorded in the raw results.

The exploratory job `22772336` stopped after source formatting changed line
positions during compiler introspection. Its partial results are excluded from
the paired comparison. Job `22772496` was stopped because its untimed workload
preparation called the quadratic eager expansion adjoint. The final campaign
`22772909` uses frozen sources and direct dictionary accumulation for input
preparation.
The paired comparison rejects different hardware, missing cases, changed logical
work, changed term counts or expectation values outside its stated tolerance.

To compare the two completed campaigns, run the report command from the
repository root. It checks hardware and numerical results before writing tables.

```bash
python -m benchmarks.engine_rates.report \
  benchmarks/engine_rates/baseline-22772909.jsonl \
  benchmarks/engine_rates/candidate-22772909.jsonl \
  benchmarks/engine_rates/INITIAL_PAIRED_RESULTS.md
```

The source snapshot directory is ignored by Git. The Slurm script accepts
`ENGINE_BENCHMARK_SOURCE` for the baseline snapshot and `ENGINE_CANDIDATE_SOURCE`
for the candidate snapshot. A candidate `ready` file permits the second run.
The script waits at most ten minutes after the baseline completes. This keeps
both measurements within the same hardware allocation while the release
candidate is built and checked separately.

## Engine phase rate

For these closed workloads, every routed contribution is a merge into an
existing key. Let $H$ be the number of exchange hits and $T_a$ be the diagnostic
absorb wall time. Also report

$$
R_{\mathrm{merge}}(P) = \frac{H}{P T_a}.
$$

This phase rate isolates destination lookup and coefficient merging more closely
than full propagation throughput. It applies here because all routed keys
already exist, no rows are pruned and no rescue round runs. The absorb phase can
include action work when held branches need rescue in other workloads. Do not
label it as a pure merge rate for those workloads. The phase timing comes from
a separate diagnostic run, not the median propagation sample.

Compare this rate at the same key width, coefficient type, term count and merge
regime. Key locality and bucket sizes can still affect it. The fixed-input action
rate, full logical update rate and merge phase rate answer separate questions.

The first complete sweep used an allocating compaction implementation. Its
84 configurations are in `INITIAL_PAIRED_RESULTS.md`. Control measurements
identified action allocation overhead and time variation. The final implementation
reuses the expansion buffer. `interleave.sbatch` repeats the 128-bit and
32768-term cases at 64 workers in baseline, final, final, baseline order.
Each process retains seven samples per case. `aggregate.py` pools matching
replicates and rejects changed hardware, binaries, work counts or expectations.

The final interleaved job is `22773514`. Its two baseline process files and two
final process files retain seven samples each. The pooled files retain all 14
samples per version. `FINAL_INTERLEAVED.md` reports their medians. Phase clocks
in pooled files are medians of the two diagnostic runs. The 8 GiB memory request
for this follow-up exceeds the first complete campaign's measured 4 GiB peak.
