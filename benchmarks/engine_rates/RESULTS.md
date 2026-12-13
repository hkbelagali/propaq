# Basis-independent performance results

This report records the numeric compaction campaign. See the
[general action follow-up](fast_path_gap/RESULTS.md) for later changes and measurements.

Use logical term-gate updates per worker-core-second as the headline rate.
Let $N_g$ be the number of live terms before gate $g$, $P$ the worker count
and $T$ the native propagation wall time.

$$
R_U = \frac{\sum_g N_g}{P T}.
$$

The unit has the same meaning for every basis. The attainable rate still depends
on algebra cost and branch count. Use the destination merge phase rate with a
matched work signature to assess the store separately. Do not require equal
full propagation rates from different algebras.

The campaign found and fixed a shared numeric arena issue. Intermediate
expansions were concatenated without merging equal keys or removing exact zeros.
Later products distributed over this redundant work. The fix merges numeric
keys in the existing expansion buffer and removes only exact zeros. It retains
first-key order and sums each key in encounter order. Symbolic expansions retain
their existing representation. Coefficient cutoff policies are unchanged.

## Final measurement

Job `22773514` used 64 physical CPU cores on `amr-190`, with an AMD EPYC 7H12
processor. All four processes had the same CPU affinity. The order was baseline,
final, final, baseline. Each process retained seven warmed samples per case.
The table uses pooled medians of 14 samples per version.

Each case had 32768 initial terms, 128-bit keys, complex128 coefficients and
eight gates. The active key space was closed. Every gate retained 32768 terms,
so each run performed 262144 logical updates. No noise or coefficient cutoff
was used. The Slurm reservation was shared with other jobs on the node.

| Basis | Baseline ms | Final ms | Gain | Logical updates per worker-second |
| --- | --- | --- | --- | --- |
| Pauli | 18.671 | 17.255 | 1.08x | 237377 |
| Majorana | 11.922 | 14.711 | 0.81x | 278422 |
| Dirac | 1123.829 | 75.238 | 14.94x | 54441 |
| Weyl dimension four | 157.194 | 75.104 | 2.09x | 54538 |
| Synthetic transfer | 19.857 | 20.080 | 0.99x | 203981 |

Pauli and Majorana use binary shortcuts in this table. Both also ran through
the general action path. All repeat counts, logical work counts and expectation
values passed the comparison checks.

The fixed-input general action diagnostic measured the following average
emission counts per input row.

| Basis | Baseline branches | Final branches |
| --- | --- | --- |
| Pauli | 1.50 | 1.50 |
| Majorana | 1.50 | 1.50 |
| Dirac | 349.00 | 3.25 |
| Weyl dimension four | 19.00 | 3.25 |
| Synthetic transfer | 2.00 | 2.00 |

Dirac and Weyl now have similar full runtimes in this workload. Equal branch
counts alone do not predict equal speed. The result is a measurement, not a
universal requirement for these algebras.

The final destination merge phase rates range from 2.08 to 3.57 million merges
per worker-second across these cases and dispatch modes. Every routed key
already existed and the claim clocks were zero. This rate measures the shared
lookup and merge work more closely than the full propagation rate. Different
key locality and bucket sizes prevent a strict equality test.

## Remaining findings

The cheap synthetic control has nearly unchanged full runtime. Its fixed-input
action diagnostic increased from 0.708 ms to 0.837 ms in the pooled results.
Numeric compaction still adds work to actions that already emit unique keys.
The final implementation reuses the input buffer to remove the allocation cost
seen in the first candidate. A remaining action-level cost is still measurable.

Majorana's pooled fast-path result appears slower. Its two baseline process
medians were 10.791 ms and 14.661 ms. The final process medians were 14.514 ms
and 14.741 ms. Thus, the final result agrees with the later baseline while the
earlier baseline was faster. The binary rotation path bypasses numeric arena
compaction. These data do not isolate a source regression in that path. They
also do not establish that the final path matches the fastest baseline.
The report retains this result rather than reporting a uniform speed gain.

The first sweep covered 84 configurations with 4096 and 32768 terms, 64-bit
and 128-bit keys, and 1, 8 and 64 workers. It used an earlier allocating
compaction candidate. In that sweep, 64 workers could be slower than 8 for cheap
small cases. The final interleaved validation covers the larger 64-worker cases.
It does not replace the whole scaling sweep for the final implementation.

## Next changes

1. Add separate setup, initial filtering, gate, reclaim and readout clocks in
   `crates/core/src/engine/run.rs`. Repeat the fast controls with an explicit
   NUMA policy. This will test whether store initialization and memory placement
   explain process-to-process variation before changing the binary path.
2. Avoid key normalization when an operation preserves a numeric expansion's
   canonical form. Scaling a canonical expansion requires exact-zero removal
   but cannot introduce duplicate keys. Keep full merging at addition, product
   and adjoint boundaries. Check the cheap action diagnostic and whole runtime
   together before accepting this change.
3. Profile generator-only work in `propaq/compiler/codegen/lowering.py`. A
   prepared gate program could hoist invariant products and Fourier coefficients
   out of the row loop. Retain compiled-program ownership and use an ephemeral
   per-gate lifetime rather than a global cache.
4. Extend the matched controls to growing, pruning and wide-key workloads.
   Profile the public input and output conversions separately. The raw term sum
   constructor and eager expansion adjoint currently use repeated linear work.
   This campaign excludes Python conversion time and avoids the quadratic eager
   adjoint in its input preparation.

No public factory or builder was added. The existing compiler descriptor
factory, runtime constructor, arena handles and callback ownership remain the
construction model. The new profiling method is private and uses the existing
worker pool.

## Artifacts

- [Metric definition and procedure](README.md)
- [Final interleaved tables](FINAL_INTERLEAVED.md)
- [Initial 84-case sweep](INITIAL_PAIRED_RESULTS.md)
- [Pooled baseline data](baseline-pooled-22773514.jsonl)
- [Pooled final data](final-pooled-22773514.jsonl)
- [Verification](VERIFICATION.md)

The pooled metadata lists the original process-level files. Those files retain
all timing samples, phase counters, CPU affinity, native binary hashes and
compiled program fingerprints. Each original campaign also has a directory of
raw gate and phase logs.
