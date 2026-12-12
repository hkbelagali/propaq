# xDSL migration plan (historical)

> This document records the superseded xDSL-to-Rust migration proposal. The
> compiler now lowers verified xDSL directly to LLVM, with numerical batch
> kernels and a general symbolic scalar tape on the shared Rust runtime. Use the
> [current compiler architecture](compiler.md) and [LLVM migration record](llvm-migration.md)
> for the active design and validation status. The gates and workflow below are
> historical proposal text, not claims that current validation is complete.

## Contract

Replace the custom compiler IR with xDSL throughout numerical and symbolic
compilation. API hygiene and maintainability are the motivation. Preserve
propagation behavior and keep steady execution within the acceptance bounds
below. A speedup is not required.

Python basis methods remain the frontend. `Basis.ir()` and `compile_basis()`
return a verified xDSL `builtin.ModuleOp`. Users never construct IR operations
to define a basis. `Basis.compile()` continues to produce a native extension.
Source errors retain basis, method, and line information.

xDSL operations, regions, values, types, and attributes are the sole compiler
program representation. Remove `Expr`, `Statement`, `Function`, `Algebra`,
`Kernel`, `to_json()`, and the `algebra.json` cache artifact. Do not implement
an xDSL wrapper around the old tree or an xDSL-to-old-IR compatibility path.
Analysis result records are permitted. A second expression tree is not.

Readable IR dumps use xDSL's printer and registered parser, saved as
`algebra.mlir`. Text is a debugging and cache artifact. Compilation consumes
the in-memory module directly. JSON remains appropriate for unrelated runtime
logs and benchmark reports. This migration does not remove those formats.

Retain generated Rust and the shared Rust engine, including storage, routing,
indexing, policies, streaming, logging, and contraction. Direct LLVM lowering,
GPU execution, new policy APIs, and rotation/Clifford API decoupling are separate
changes. Preserve the existing `noise`, `keep`, and `noise_key` hooks completely.

## Target compiler

1. Python AST importer constructs verified xDSL functions and SSA regions.
2. Algebra analyses and rewrite passes transform the module in memory.
3. Kernel lowering converts expansion results into streaming emissions where
   safe and retains materialized expansions where required.
4. Numerical or symbolic lowering produces Rust from xDSL operations.
5. Existing guarded Cargo builds compile and cache the extension.

Define `propaq` dialect operations with IRDL. Reuse `builtin`, `func`, `scf`,
`arith`, `math`, and `complex` operations when their semantics match. Provide
custom types for width-aware bitmasks, terms, and expansions. Custom operations
cover term access/construction, mask transforms, algebra operations, and emissions.
Keep lower-level emission operations in a separate module once necessary.
Use explicit types and verifiers rather than an opaque operation carrying a
serialized program or string-dispatched expression payload.

Specify scalar semantics before lowering. Signed integer bounds, Python floor
division/remainder, checked conversions, real/complex promotion, and negative
shift/index handling. Generic arithmetic operations must not silently substitute
LLVM undefined behavior or different overflow/division semantics.

Represent assignments with SSA values and block/region arguments. Preserve
branch joins, loop-carried values, bounded range/subset iteration, and early
returns. Use structured control flow where possible and explicit function CFG
where required. Do not lose early-return semantics to simplify `scf` lowering.

Bitmasks retain logical width independently of storage words and `n_units`.
Preserve independent state layouts, cross-word operations, interleaving,
projections, prefix parity, subset enumeration, and compatibility checks.
Only hoist operations proven total under their original guards.

Expansion semantics include zero, duplicate-key merging, complex factors,
products, adjoints, and snapshot emissions. Do not introduce truncation into
intermediate algebra products or propagate newly emitted terms within the same
action. Symbolic values may affect coefficients but not keys, control flow,
integer values, or iteration bounds.

## Work packages and order

| Step | Owned files and work | Completion evidence |
| --- | --- | --- |
| 0. Baseline | Capture exact working-tree sources, installed extension hashes, dependencies, flags, generated Rust, and representative numerical/symbolic results under `target/xdsl-migration/baseline`. Preserve the dirty tree without resetting or committing it. | Independent baseline environment can run its own compiler and native paths. Timings and build RSS recorded. |
| 1. Foundation | Add `compiler/dialects/` and IR printing/fingerprinting support. Define operation contracts and registration. Pin a tested xDSL release in `pyproject.toml`. | Positive/negative verifier tests. Parser/printer round trips. Deterministic fingerprints in fresh processes. |
| 2. Frontend | Rewrite `compiler/frontend.py` to emit xDSL directly. Update `Basis.ir()` and compiler exports. | Pauli, Majorana, Dirac, Weyl and custom test programs verify. Source diagnostics and control-flow semantics preserved without Cargo. |
| 3. Analyses | Port `passes/{analysis,fold,rotation,storage}.py` to SSA analyses and xDSL rewrite/pass APIs. | Existing proof/optimization cases ported. Unsafe transforms rejected. Supported capabilities and index folds retained. |
| 4. Numerical kernels | Replace `passes/kernel.py` and `codegen/rust.py` consumers with xDSL emission lowering and Rust generation. | Numerical/custom noise hooks pass dense/reference tests. Streaming cases retain allocation-free emission structure. |
| 5. Symbolic kernels | Port `codegen/symbolic.py`, angle-dependency checks, and general/rotation symbolic generation. | Complex actions, phases, frequency grading, surrogate noise, evaluation, gradients and persistence pass their existing coverage. |
| 6. Integration | Replace cache identity/artifacts in `build.py`. Update `regen.py`, generated built-ins, and intrinsic identities. Preserve mode selection and PyO3 interfaces. | Fresh/warm JIT, concurrency locks, native regeneration checks, wheel/sdist and installed-wheel custom JIT pass. |
| 7. Cutover | Delete the old IR and obsolete visitors, update tests/docs/notebooks and CHANGELOG. Run correctness and performance gates. | All live compiler consumers use xDSL. No legacy fallback or serialized program remains. |

Steps 1 and 2 establish a shared contract before parallel edits. Step 3 follows the
frontend. Numerical and symbolic work may overlap only after agreeing on the
kernel operation contract. Build/cache integration follows stable codegen.
Every merge-sized change must have focused validation before the next stage.
Temporary migration comparisons use the isolated baseline, never a production
fallback to the old compiler. The baseline snapshot is the exact pre-port dirty
checkout, not merely its Git HEAD.

## Cache and installation

Use deterministic generic xDSL assembly with stable SSA numbering and sorted
metadata for the program fingerprint. Exclude source locations and incidental
printer names. Include all semantic attributes, layouts, constants, and declared
capabilities. Test that semantic changes change the fingerprint while equivalent
printing in fresh processes does not. This is cache identity, not a proof of
mathematical equivalence.

Namespace the new cache separately. Include the pinned xDSL version, compiler
pipeline revision, selected numerical/symbolic mode, generated source,
dependency sources/lockfile, Rust flags, CPU features, and Python ABI in the
appropriate cache/build identities. Preserve atomic writes, build locks, and
failure logs. Never reuse an old loaded extension under a colliding module name.
Cloning or regenerating modules prevents mutable pass execution from corrupting
subsequent `Basis.ir()` calls or another compilation mode.

Regenerate native Pauli/Majorana implementations from xDSL, including their
rotation aliases and intrinsic identities. Explicitly version changed algebra
identities and test file behavior. Compatibility aliases, if retained, are data
identity mappings and never an old-IR implementation. Wheel Rust sources remain
generated from canonical crates rather than becoming a maintained source mirror.

The port pins xDSL 0.79.0 and raises the Python floor from 3.10 to 3.11,
matching the dependency requirement. Validate the dependency's actual wheel
API before implementing and update package metadata, typing targets, CI, and
installation documentation together. xDSL is a normal dependency because users
compile custom bases after installation. No LLVM/MLIR installation is required
for the retained Rust backend.

## Acceptance gates

These are proposed migration thresholds, not measurements already achieved.

| Area | Gate |
| --- | --- |
| Numerical behavior | Existing assertions and tolerances pass, with matching final term keys/counts on fixed comparison workloads. Retain each test's precision-specific tolerance, including the Dirac Hubbard absolute tolerance of 2e-11. |
| Compiler behavior | Verifier failures, source diagnostics, guarded traps, mask bounds, branch joins, and symbolic restrictions pass. Independent dense/Python references cover transformations. |
| Backend coverage | General and rotation kernels, native/JIT, numerical/surrogate, real/complex storage, one/four workers, policies, wrappers, streaming, files, hybrid and extrapolation pass. |
| Steady execution | Geometric mean candidate/baseline wall-time ratio <=1.05. No representative case may exceed 1.10 after repeat confirmation. Measure each compilation mode against the same baseline mode. |
| Memory | Representative steady-runtime RSS <=1.10x baseline and all local build/test/example runs stay within the existing absolute guard. Record cold compiler/build RSS separately. |
| Startup | Report Python import, frontend/passes/codegen, cold Cargo build, and warm-cache load separately. Investigate >1.5x frontend or >1.2x end-to-end startup regressions. These are review triggers, not promises that dependency import is free. |
| Packaging | Fresh wheel compiles a custom basis. Sdist contains all dialect/pass code and canonical Rust dependencies. Regeneration is deterministic. |
| Removal | No production imports of old node classes, `Algebra.to_json`, `algebra.json`, JSON round trips, or old-IR Rust/symbolic codegen. |

Capture matching compiler flags, CPU, affinity, seeds, workloads, release profile,
Python/dependency versions, and extension hashes. Run baseline and candidate in
fresh processes in alternating order, with three rounds of seven timing samples.
Report dispersion and rerun threshold breaches with longer workloads before
classifying a regression. Small noisy timings are insufficient evidence.

The proposal extended a scale comparison script that is not part of the current
tree. The script `benchmarks/bench_llvm.py` now compares LLVM and baseline
backends. A complete comparison also needs bounded Dirac and Weyl cases, noise,
truncation, and surrogate evaluation. An untimed phase-profile run diagnoses
scan, emission, and merge changes. Compilation and input conversion remain
outside steady execution timings.

Start with compiler-only verifier/frontend/pass tests, then guarded Rust/JIT
integration, full Python and Rust checks, fresh packaging, and examples. Existing
coverage includes 1,121 Python and 260 Rust tests. Counts may grow. Run all
14 previously passing notebooks and both Dirac scripts. The Julia AOT notebook
has an existing 1,500 MiB image-build limitation. Report it separately and do not
declare it fixed or relax the guard as part of this migration.

## Resource budget

Only one heavy build, test, or benchmark job runs at a time. Use
`python scripts/memory_guard.py --limit-mib 1500 -- COMMAND`, one Cargo job,
disabled Cargo incremental builds, one BLAS/OMP/Numba thread, and the inherited
4 GiB per-process address-space ceiling. Retain the 768 MiB available-memory
floor. Functional checks use one available CPU. Performance runs use explicit
one/four-worker affinity with the same 1,500 MiB aggregate RSS limit. Scale down
workloads that exceed the budget. Do not substitute a larger default memory
allowance. Record guard failures as incomplete validation.

## References

- [xDSL documentation](https://docs.xdsl.dev/)
- [xDSL package and Python requirement](https://pypi.org/project/xdsl/)
- [Optional MLIR interoperation](https://docs.xdsl.dev/guides/mlir_interoperation/)
- [Current compiler architecture](compiler.md)
- [LLVM benchmark script](https://github.com/hkbelagali/propaq/blob/main/benchmarks/bench_llvm.py)
