# LLVM batch-kernel experiment

This page records the initial LLVM prototype and its measurements. The
[compiler architecture](compiler.md) describes the full replacement, including
general expansion products and symbolic lowering. The current API uses
`Propagator`; LLVM compilation is part of the ordinary compiler dependency set.

```python
from propaq import Circuit, Pauli, Propagator, Rotation

propagator = Propagator(basis=Pauli, n_threads=1)
result = propagator.expectation_value(
    Pauli(2, n_units=2),
    Circuit([Rotation(Pauli(1, n_units=2), 0.3)]),
)
```

The initial experiment replaced gate actions while generated Rust still
provided weights, overlaps, bindings, and index metadata. It proved fixed
batch actions could retain throughput through the shared engine. The full
replacement moves those remaining algebra hooks into a compiled descriptor
and removes source generation.

`benchmarks/bench_llvm.py` compares warmed backend execution in separate
processes, with one Rayon pool each and alternating backend order. Pass
`--baseline-python` for the reference compiler environment. Every sample checks
expectations and term counts. Run under `scripts/memory_guard.py` with bounded
virtual memory and affinity matching the worker count.

## Runtime measurements

Measured on WSL2 with an Intel i7-14700HX, llvmlite 0.48.0 / LLVM 22.1.0,
and rustc 1.92.0 / LLVM 21.1.3. Both paths use the same shared Rust engine and
native CPU features. Guarded Rust builds used one job, LTO disabled, 32 codegen
units, and no debug information. These measurements compare LLVM actions with
compiled Rust actions, with Clifford deferral disabled on both paths.

Each case uses batch size 256 and three fresh-process rounds of 15 timed calls
per backend. Ratios divide the median LLVM time by the median Rust time;
values below one favor LLVM. Affinity matches the worker count.

The scale runs use 65 units and preserve complete, untruncated operators:

| Basis | Gates | Workers | Final terms | Rust | LLVM | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pauli | 35 | 4 | 1,391,264 | 112.233 ms | 108.085 ms | 0.963 |
| Pauli | 35 | 8 | 1,391,264 | 90.154 ms | 87.516 ms | 0.971 |
| Majorana | 36 | 4 | 481,427 | 44.992 ms | 43.198 ms | 0.960 |
| Majorana | 36 | 8 | 481,427 | 42.730 ms | 42.239 ms | 0.989 |
| Pauli | 30 | 4 | 395,947 | 37.056 ms | 35.064 ms | 0.946 |

The measured scale cases show comparable throughput, with LLVM about 1–5%
faster. These are WSL measurements; the benchmark is ready to repeat on the
target HPC machine. A 65-unit, 38-gate Majorana attempt exceeded the 1500 MiB
aggregate memory budget and was terminated by the guard; it has no timing result.

The smaller-case matrix records latency overhead separately:

| Basis | Units | Gates | One worker | Four workers |
| --- | ---: | ---: | ---: | ---: |
| Pauli | 10 | 22 | 1.071 | 1.273 |
| Pauli | 10 | 28 | 1.090 | 1.336 |
| Pauli | 65 | 22 | 0.955 | 1.026 |
| Pauli | 65 | 28 | 0.982 | 1.000 |
| Majorana | 10 | 22 | 1.188 | 1.333 |
| Majorana | 10 | 28 | 1.160 | 1.082 |
| Majorana | 65 | 22 | 1.055 | 2.316 |
| Majorana | 65 | 28 | 0.808 | 1.243 |
| Geometric mean | | | 1.032 | 1.281 |

The sparse four-worker Majorana outlier has only 525 final terms. Its original
median times were 0.900 ms for Rust and 2.084 ms for LLVM. Small parallel cases
have significant latency variation in this WSL environment. A separate repeat
of this case with five rounds of 31 calls measured 1.365 ms versus 1.644 ms
(ratio 1.204); the original 2.316 ratio was not reproduced.

The prototype demonstrates direct LLVM actions running through the shared Rust
engine with comparable throughput on these larger cases. It does not establish
uniform performance parity: several small cases exceed a ten-percent slowdown.
Small-case latency is accepted; throughput at scale is the priority.
These measurements preceded the complete compiler replacement; its validation
is recorded separately in [the migration record](llvm-migration.md).

Validation passed 26 Python kernel/integration tests, including eager custom-basis
and dense matrix comparisons, and all 265 Rust workspace tests. Peak aggregate
RSS across passing validation was 1,027 MiB. Completed scale measurement groups
stayed below 630 MiB. Reports and raw samples are saved under `target/llvm-batch/`.
