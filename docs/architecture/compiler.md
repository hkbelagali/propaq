# Compiled operator actions

Python basis methods lower to verified xDSL, then to LLVM kernels. One native
extension runs every compiled basis through the same Rust engine. Defining a
basis does not generate Rust source, create a Cargo project, or require a Rust
toolchain. Pauli, Majorana, Dirac, and custom bases use this pipeline.

The [migration record](llvm-migration.md) describes the replacement work. The
[batch-kernel measurements](llvm-batch.md) record the preceding scale experiment.

## Frontend and IR

`Basis` subclasses implement `n_bits`, `product`, `adjoint`, `weight`,
`overlap`, and `conjugate`. These required methods form an abstract interface.
A sized bitmask can supply the unit count. Integer masks require keyword-only
`n_units`. Optional methods define basis noise, noise keys, and keep predicates.
The [custom basis guide](../guides/custom-basis.md) describes the supported
Python subset.

`compiler.frontend` parses method source into an xDSL `builtin.ModuleOp`.
Types cover sized masks, terms, expansions, i64 integers, f64 reals, complex
numbers, and booleans. Regions represent conditionals, loop-carried values,
and early returns. Verifiers check types, calls, terminators, and SSA scope.
Source errors identify the basis, method, and line.

xDSL is the semantic program representation. Compilation consumes the module
directly. There is no JSON program or intermediate expression-tree interpreter.
`Basis.ir()` returns the verified module for inspection. Module identities use
stable generic xDSL assembly without source locations or SSA name hints.

Repeated `Basis.compile()` calls reuse the traced module and its digest for each
basis and compiler-option combination. A lightweight signature invalidates this
cache when inherited methods or traced scalar constants change. System sizes
retain separate LLVM programs within that cached module.

The Python backend adapter is a module-level object with instance-owned native
state. It releases the native propagator and its worker pool when the adapter
is deleted, without waiting for cyclic garbage collection. It caches callable
factories for term sums, propagators, surrogate propagators, and term streamers.
Use `module.TermSum(...)` or `module.TermSum.from_file(path)` to create term
sums. Use `module.Propagator(**known_native_options)` and
`module.SurrogatePropagator(**known_native_options)` to create propagators.
Use `module.TermStreamer.from_file(path)` to stream saved terms. Each
propagator instance owns its native state and compiled module.

`compiler.passes.pipeline` optimizes a clone, preserving the frontend snapshot.
It fuses compatible projections and bit counts while preserving guards and
short-circuit evaluation. The rotation pass recognizes real two-branch XOR
actions. The fold pass constructs typed index-mask functions by transposing
proven linear expressions. Unsupported transposes retain a compiled per-bit
probe evaluated once per generator.

## LLVM lowering

`compiler.codegen` constructs LLVM instructions through llvmlite's IR builder.
Structured SSA regions lower to blocks and phis. Logical mask widths remain
explicit even when the physical storage has padding. Shifts, slices, prefix
parity, interleave, subset iteration, and scalar operations preserve their
Python semantics within the compiler's i64 scalar contract.

Each program specializes the system size and physical word count. Storage uses
one, two, four, eight, sixteen, thirty-two, or sixty-four u64 words, covering
up to 4096 operator bits. Native CPU features and LLVM optimization are enabled
without fast-math. Structurally proven binary rotations retain the native
phase-only sine tolerance, avoiding spurious branches near multiples of $\pi$.

Proven numerical binary rotations also export a pure scalar sign function. Rust
updates the retained cosine coefficient and constructs the XOR child directly,
calling LLVM only for the algebra's sine sign. The same sign resolves claimed
held-back branches, without replaying a full batch action. This applies to
recognized custom bases as well as Pauli and Majorana. Explicit batch kernels
and other actions retain their checked batch or arena paths. The direct path
also skips the parallel post-action reclaim pass when cosine is nonzero.
Native rotation emission already applies the required policies, so the pass
would return immediately on every partition.

Recognized fixed actions have an allocation-free batch entry point. Eligibility
depends on the algebra proof, including for custom bases. General actions use
native arena operations for expansion construction, addition, scaling, products,
and adjoints. They support variable branch counts and expansion-valued products,
including Dirac propagation. The arena retains scratch capacity across calls
and releases row-local handles after output has been copied.

Symbolic lowering uses the same control flow and masks, replacing angle-dependent
real and complex values with handles to the existing Rust scalar DAG. Native
operations construct the DAG. No Python algebra callback runs per term.
Angle-dependent control flow, keys, and integer values are rejected before
symbolic compilation. Readout tapes retain native evaluation, batching,
simplification, frequency truncation, and persistence.

## Runtime contract

The native `CompiledBasis` descriptor contains checked metadata and immutable
function pointers for actions and batched queries. Every run owns a descriptor.
There is no global current algebra or thread-local basis selection. The Python
binding retains the complete compiled program, including every executable owner,
while Rust releases the GIL and runs its thread pool.

The compiler and extension check a versioned ABI before executing kernels. Its
function table supplies native scalar and expansion operations to generated
code. Query kernels handle canonicalization, weight, overlap, keep predicates,
and noise keys. Action kernels receive packed source rows, a shared generator,
angle, generator phase, and the per-call arena. Numerical, symbolic, basis-noise,
product, and adjoint entry points share the contract.

The engine invokes a kernel on a source snapshot. Rust retains unchanged keys,
routes children to destination partitions, merges duplicates, applies policies,
and removes zeros. New terms do not propagate again within the same gate.
Malformed output or query failure aborts the run rather than selecting an
unrelated algebra implementation.

An optional linear fold drives the existing inverted index. Its mask is computed
once per gate and shared across partitions. `PROPAQ_ENGINE_DEBUG` reports the
number of claimed rows alongside fold and reclaim diagnostics. Fixed actions
keep reusable batch buffers. General actions
emit through the arena. Weights and overlaps are queried in batches. Proven
position bounds inform inline storage sizing. Other bases retain adaptive
overflow storage.

The runtime constructs scaled expansion results directly from borrowed terms.
It retains owned input keys across reentrant product and adjoint callbacks.
Gate memo entries own independent values.
Emission transfers terms when it invalidates the row handles.
General actions process at most 4096 source rows per call and route each batch before continuing.
The arena exchanges owned emission buffers with the partition instead of copying their records.
These buffers remain private to each worker and preserve source and contribution order.
Key copies use the bulk slice constructor for all word counts.
These operations preserve the runtime ABI and numerical compaction order.
The [copy and dispatch measurements](../../benchmarks/generic_scaling/ROUND3.md) compare the retained changes with the previous engine.

When no direct numeric action is available, bounded numeric expansion groups remain LLVM values.
The compiler preserves exact-zero behavior, first-key order, and the order of coefficient additions.
It materializes a group at dynamic boundaries with one buffer callback.
Symbolic values, unbounded products, and dynamic expansion regions retain arena handles.
Successful direct numeric kernels retain their previous lowering.
The selection uses IR bounds and available kernels rather than basis names.

The internal runtime ABI is `2.22`. Matching Python and native extensions must be rebuilt after an ABI change.
The compiler and benchmark adapters reject mismatched versions before execution.
The [numeric lowering report](../../benchmarks/generic_scaling/ROUND4.md) contains measurements, limits, and reproduction instructions.

Set `PROPAQ_WORKER_STATS=1` to record scan and exchange durations for each partition.
The engine writes JSON records to standard error when it collects final phase statistics.
Each partition record includes input rows and emitted branches for each scan.
Run records separate initialization, gate execution, and result readout.
Records describe partitions. They correspond to workers when each pinned worker owns one partition.
Elapsed durations include stalls and do not measure useful instructions.
Recording and output add overhead. Use separate runs for profiling and runtime comparisons.

The optional Rust feature `runtime-profiling` counts Runtime API calls in thread-local storage.
Diagnostic tools must reset and collect those counts on each worker.
Ordinary builds omit these counters.
The [CPU measurement report](../../benchmarks/generic_scaling/CPU_REPORT.md) describes separate hardware, callback, allocation, and memory latency measurements.

Direct binary rotations use that shared fold on small partitions too, allowing
the coefficient precheck to reject a branch before reading its key or calling
LLVM. The former per-partition size threshold is unnecessary for a shared mask.

Clifford deferral remains an explicit basis capability. The runtime constructs
tableau images from compiled actions and composes them using compiled products.
It requires a proven binary rotation and single-term products with the needed
phase structure. The Python frontend conservatively disables deferral whenever noise or
truncation is configured, so policies always see physical keys.

Uniform and keyed damping, basis-defined noise, compiled custom policies,
truncation, live-term floors, logging, progress, compressed term files, and streaming remain
shared engine mechanisms. Policy metadata uses the descriptor's basis kind.
A proven weight bound permits weight-only noise tables. Unproven bounds retain
the dynamic resolver without clamping custom weights.
Term-file identity describes the algebra and is independent of the LLVM target,
compiler ABI, execution specialization, and symbolic representation.

## Build options and caching

`propaq.compiler.options.BuildOptions` is a frozen dataclass. It holds the
program variants of one compilation. The fields are `surrogate` and `clifford_frame`.
The constructor rejects non-boolean values.
Use `dataclasses.replace` to derive a variant. The check runs again for the
derived record.

`compiler.build.build_module(basis, options)` is the typed entry point. The
function `compiler.build.build(basis, *, surrogate, clifford_frame)`
keeps the keyword interface and calls it. The module cache key combines the
basis class, the basis signature, and the options record. A capability error,
such as a missing `clifford_frame` declaration, raises `ValueError` before the
adapter is created.

LLVM has no other backend in the tree. The compiler therefore has no backend
selector and no abstract code generator. Both LLVM entry points call
`codegen.jit.jit_compile`. It parses the IR, optimizes at level 3 for the host CPU,
verifies the module, and returns the engine, module, and target machine. The
caller must keep these objects alive for as long as the machine code runs.

Two small class contracts enforce required hooks. `DynamicBitMasks` is a mixin
for the batch emitter. It requires `_api_call` from every concrete emitter.
The adapter factories for term sums and term streamers share one abstract base
class. A subclass selects the native reader. The base class adds the identity of
the compiled module to every `from_file` call.

## Compilation and wrappers

`Basis.compile()` returns a cached module adapter. It captures verified xDSL
before specialization, so subsequent runs do not inspect Python algebra methods.
`module.program(n_units)` compiles and caches machine code for an exact size.
The first propagation requests it automatically. `program.module_ir` exposes optimized
LLVM assembly. Target/ABI fingerprints are separate from semantic source hashes.

The adapter exposes raw term containers and native propagators from the single
extension. Named Pauli/Majorana propagators convert their public term and circuit
formats into the same generic frontend. Framework adapters build on these Python
APIs. Legacy native term containers remain useful for eager construction and
format conversion. They do not select the propagation algebra.

Native `PauliString` and `MajoranaMonomial` multiplication, commutation, and
diagonal expectations also use the compiled Python basis. The first call
compiles the program for that size. Later calls reuse the cached program. The descriptor
retains the LLVM executable for the full call. Binary operations require equal
system sizes. A zero-size identity uses the one-unit identity program.
Storage codecs handle layout and file conversion only. `RuntimePropagator`
uses `RuntimeBasis` and retains the compiled descriptor while Rust runs
without the Python interpreter lock.
The generated native algebras and the `propaq-bases` crate have been removed.
The term-file identity table retains only the current Pauli and Majorana
fingerprints. These entries connect compiled files with native storage readers.
Retired test-run fingerprints are rejected.

The Rust backend separates computation from Python bindings.
`propaq-core` owns the basis-neutral engine,
storage, policies, and scalar expressions. `propaq-surrogate` builds and
evaluates scalar tapes. `propaq-hybrid` contracts observables with matrix
product states. `propaq-python` binds these components to Python, and the
`propaq` extension crate exports their Python interfaces.

In `propaq-python`, `term.rs` defines raw keys and `codec.rs` defines storage
contracts. Built-in `codec.rs` files convert native term layouts.
`lowering.rs` validates gate metadata and parameter slots. `logger.rs` owns
numerical gate logs. In `propaq-surrogate`, `build.rs` constructs symbolic
readouts, `model.rs` evaluates and saves them, and `reporting.rs` defines
their diagnostic records. Numerical and symbolic runs use the same core engine.

Only building the reusable Rust extension requires Cargo. Development builds,
tests, examples, and benchmarks run serially under the process-group memory
guard. It has a 1500 MiB aggregate RSS limit, a 4 GiB process address-space
ceiling, a 768 MiB available-memory floor, and one Cargo/BLAS worker. Scale
comparisons isolate backend processes, match CPU affinity, and exclude
compilation and conversion.
