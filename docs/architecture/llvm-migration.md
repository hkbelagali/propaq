# LLVM compiler replacement

Implementation complete. Validation results are recorded below.

The compiler target is Python basis methods, then verified xDSL, then LLVM kernels,
loaded by one reusable Rust extension. xDSL remains the semantic IR. No
per-basis Rust source, generated Cargo project, JSON program, or Python
propagation fallback remains in the completed path.

The Rust engine keeps width-specialized storage, indexing, routing, merging,
policies, files, progress, and logging. Each run receives its own immutable
compiled basis descriptor and retains the LLVM owner throughout execution.
There is no process-global current basis or thread-local algebra selection.

## Work

1. Define the runtime descriptor, arena ABI, and batch query/action contracts.
2. Lower complete typed xDSL functions, control flow, masks, and expansion
   algebra to LLVM. Retain the proven fixed binary batch fast path.
3. Route weights, overlap, canonicalization, keep, noise keys, and basis noise
   through the descriptor in the shared Rust engine.
4. Lower symbolic coefficients to the existing Rust scalar DAG through native
   arena operations. Preserve surrogate evaluation, policies, and persistence.
5. Expose universal bindings and replace per-basis Cargo builds with LLVM
   compilation and a Python module adapter. Migrate named wrappers.
6. Remove obsolete Rust/symbolic source emitters, regeneration, packaged JIT
   source dependencies, compiler tests of generated Rust text, and old cache
   mechanisms. Update examples and documentation.
7. Validate built-ins, custom Weyl, Dirac, noise/truncation, surrogate models,
   files/streaming, wrappers, and examples. Repeat scale benchmarks.

## Validation

Compile and test serially with the 1500 MiB aggregate RSS guard, 4 GiB process
address-space limit, 768 MiB available-memory floor, and one Cargo/BLAS worker.
Never raise the limits to finish a build. Runtime measurements use separate
processes with matching CPU affinity and exclude compilation and conversion.
Small-case latency is accepted. Performance at scale is the acceptance target.

The previous compiler and measured scale baseline are preserved under
`target/llvm-migration/baseline`. The existing `target/llvm-batch` reports cover
Pauli up to 1.39 million terms and Majorana up to 481,427 terms with four/eight
workers. Both numerical and symbolic paths must have explicit tests. Unsupported
or incomplete features must not silently call the retired compiler.

The named wrappers enable Clifford deferral without policies. Configured noise
or truncation selects the physical-key path, matching the generic frontend.
The general engine removes cancelled rows and applies cutoffs after merging
contributions. The retired specialized loop filtered emissions differently, so
pruned expectations and diagnostic counts can differ. The native v0.1.8 golden
data remains an archive. Migration tests use a separately captured float64
reference from the preserved Rust-generated compiler, checking exact counts
and tight expectation tolerances with one and four workers. The 27-million-term
case is excluded from this local reference capture.

## Release scale results

Measured on WSL2 with 65 units, 35 Pauli gates or 36 Majorana gates, and batch
size 256. Each median combines three rounds of fifteen samples. Backend order
alternates and workers run in separate processes with matched affinity.
Compilation and frontend conversion are excluded. Every timed sample validates
its result, and each paired run checks identical live-term counts and expectations
within 1e-12. The reference is the preserved previous Rust-generated compiler.

| Basis | Workers | Live terms | Uniform damping | Rust ms | LLVM ms | LLVM/Rust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pauli | 4 | 1,391,264 | 0 | 111.099 | 86.240 | 0.776 |
| Pauli | 4 | 1,391,264 | 0.01 | 163.774 | 102.209 | 0.624 |
| Pauli | 8 | 1,391,264 | 0 | 106.884 | 101.593 | 0.950 |
| Pauli | 8 | 1,391,264 | 0.01 | 146.258 | 110.082 | 0.753 |
| Majorana | 4 | 481,427 | 0 | 47.575 | 50.369 | 1.059 |
| Majorana | 4 | 481,427 | 0.01 | 78.167 | 64.263 | 0.822 |
| Majorana | 8 | 481,427 | 0 | 50.744 | 53.546 | 1.055 |
| Majorana | 8 | 481,427 | 0.01 | 79.533 | 73.428 | 0.923 |

The largest observed slowdown is 5.9%. The largest speedup is 37.6%. These
measurements cover binary rotations, readout, and uniform noise. They do not
establish a throughput comparison for general expansion-valued or symbolic
kernels. Raw samples, CPU/LLVM/compiler settings, and guard logs are under
`target/llvm-migration/scale-final-*`.

## Completed checks

The counts below are a historical record from the migration of 2026-12-10. They are not the current test baseline.

- 1,183 Python tests passed across 90 isolated processes, with 12 cases
  skipped and 88% Python coverage. This includes installed-wheel compilation of
  a user basis with an empty executable search path and no bundled Rust sources.
- All 270 workspace Rust tests passed. Strict Clippy, mypy, Ruff, and formatting
  checks passed. Native stubs include the universal runtime classes.
- All eleven usage notebooks, two Dirac scripts, and the C, Rust, and batch ABI
  plugin notebooks passed. Executed copies and logs are under
  `target/examples-llvm`.
- Final release builds peaked at 1,053 MiB RSS. The scale matrix peaked at
  692 MiB. Guards retained the 1,500 MiB RSS budget and 4 GiB address-space limit.
  The example runner caps allocator arenas and global library thread pools.

Julia AOT image generation remains unverified within the pre-existing guard
budget. The 27-million-term golden case was excluded from the local reference
capture. Neither limit was raised. General expansion-valued and symbolic kernels
have correctness coverage, but the scale throughput comparisons above cover
Pauli and Majorana numerical propagation.
