# Matched-work engine calibration

The shared engine can execute this workload faster than the current Dirac and
Weyl action implementations. A validated fixed-output replay takes about 21 ms
for Dirac and 20 ms for Weyl. It preserves physical visits, destination keys,
routed contributions, merge hits and numerical results for the captured domain.
This is an attainable calibration for these gates, not a general basis engine
replacement or a theoretical lower bound.

## Results

Job `22781779` used 64 physical cores on `amr-192`, an AMD EPYC 7H12 node.
All cases use 32768 terms, 128-bit keys, complex128 and eight gates. Each run
has 262144 logical updates. There is no cutoff, noise, growth or rescue round.
Two processes retain seven samples per variant, for 14 pooled samples.

| Basis | Real ms | Arena replay ms | Fixed replay ms | Real / fixed |
| --- | --- | --- | --- | --- |
| Pauli | 20.002 | 21.876 | 16.280 | 1.23x |
| Majorana | 20.018 | 26.722 | 20.401 | 0.98x |
| Dirac | 72.547 | 27.379 | 20.999 | 3.45x |
| Weyl dimension four | 90.668 | 28.262 | 20.171 | 4.49x |

Pauli and Majorana retain their normal binary path in the real column.
The [checked paired report](PAIRED_RESULTS.md) also includes their forced
general path, all work counts, process CPU times and observed wall-time ranges.
The [pooled samples](PAIRED_RESULTS.jsonl) retain every input timing sample.
Process source files and diagnostic logs are retained next to this report.

Fixed replay reaches 195054 logical updates per core-second for Dirac and
203063 for Weyl. It reaches 251603 for Pauli and 200773 for Majorana. This
supports a similar full-engine calibration range for these closed workloads
once action computation is replaced. It does not establish a universal rate.

Process CPU time also decreases. Dirac uses 2186.6 ms for the real action,
531.7 ms for arena replay and 316.4 ms for fixed replay. Weyl uses 2808.4 ms,
628.9 ms and 328.8 ms respectively. Binary Pauli and Majorana use less process
CPU time than either replay control. Replay does not establish an improvement
to their normal binary implementations.

The shared node has substantial wall-time variation. For example, Dirac real
samples range from 49.5 to 160.8 ms and fixed samples range from 12.6 to
87.4 ms. The report retains these outliers. Ratios are observed pooled medians,
not guaranteed production gains or confidence bounds. Compare versions within
this campaign rather than treating changes from earlier jobs as regressions.

## What is matched

The original compiled numeric action captures every source key for all four
distinct generator and angle pairs. That is 131072 source-gate rows per basis.
The capture contains ordered destination keys and complex factors, including
retained source branches. No coefficient threshold removes small values.

The table uses the low four key bits and spectator popcount modulo four as a
compact selector. This selector is accepted only after exhaustive equality
checks over the complete input domain. Destinations must stay in that domain
and leave all spectator bits unchanged. Closure makes the same checks apply
to every evolving propagation state in the eight-gate run. Unsupported gates,
angles or table classes fail instead of producing a fallback answer.

Both replay interfaces are checked against every captured branch. The normal
binary implementations retain their own floating-point evaluation order.
Tests compare complete final coefficient maps with the general reference.
Large timed runs compare expectation values and term counts. Physical visits,
emitted contributions, declined rows and destination merge hits must match.

Arena replay creates output expansions through the existing runtime callbacks.
It removes basis product, adjoint and trigonometric evaluation from row actions.
Fixed replay writes the same outputs through the existing fixed-capacity ABI.
It also removes intermediate arena construction. Both retain the original basis
ingestion and expectation readout functions. Both preserve the original row
selection when it applies. A single worker pool is reused across timed variants.

The replay table and code remain owned by the descriptor until its last call
returns. The implementation reuses `jit_compile`, `CompiledBatch` and the existing
descriptor constructor. A frozen data record and a named capture constructor
enforce the finite-domain invariants. No new production backend, factory
hierarchy, runtime ABI field or dependency is introduced.

## Interpretation and fix plan

The real-to-arena comparison removes action algebra and its repeated preparation.
It does not distinguish essential row algebra from avoidable repeated work.
The arena-to-fixed comparison also changes allocation and output handling.
These are ablations rather than an exact additive runtime decomposition.
The controls demonstrate opportunity on this finite workload. They do not prove
that a production implementation can realize the complete observed gain.

1. Split gate preparation from row evaluation in the compiler. Dirac currently
   constructs the rotation expansion from generator products and adjoints.
   Weyl constructs Fourier coefficients and generator powers. Prepare the
   source-independent values once per gate, with ownership independent of row
   handles. Measure this version against both replay controls to isolate the
   benefit from preparation alone.
2. Lower actions with a proven finite branch bound into the existing fixed
   output interface. Write keys and factors into reusable output slots. Derive
   eligibility from the program and prepared gate rather than the basis name.
   Keep the general path when the bound is unknown or a symbolic action needs it.
   The observed capacity of four in this workload is not a global Dirac bound.
3. Validate the optimized path with arbitrary angles, phased generators,
   multiple key widths, alternate gates and small contributions to existing
   terms. Preserve the current coefficient cutoff contract. Then repeat
   matched measurements at larger working sets and with growth and pruning.

These production compiler changes are not part of this calibration. The current
change adds the diagnostics, controls, validation and reproducible comparison.

## Reproduction

Set `PROPAQ_ENV_SCRIPT` and `PROPAQ_VENV_ACTIVATE` for the build environment.
Set `ENGINE_MATCHED_SOURCE` to an immutable source snapshot containing the
compiled extension and benchmark modules. Submit from the repository root.

```bash
sbatch benchmarks/engine_rates/matched_work/amr.sbatch
```

The script verifies the AMR CPU model and 64 physical core identities. It runs
one process in forward order and one in reverse order. Each process alternates
real, arena and fixed samples using the same worker pool. Timing excludes table
capture, JIT compilation, validation, Python conversion and logger overhead.
It includes native ingestion, propagation and expectation readout.

Generate a new report with the retained process files.

```bash
python -m benchmarks.engine_rates.matched_report \
  benchmarks/engine_rates/matched_work/REPRODUCED_RESULTS.md \
  benchmarks/engine_rates/matched_work/process-a-22781779.jsonl \
  benchmarks/engine_rates/matched_work/process-b-22781779.jsonl
```

The report rejects different hardware, code hashes, work signatures, numerical
results, repeated case identifiers or missing variants. It retains all samples
and writes separate phase records for each process. Output files are exclusive
so the command cannot silently replace a previous result.

See [verification](VERIFICATION.md) for the checks and their limits.
