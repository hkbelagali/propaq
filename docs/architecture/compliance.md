# Compliance review

This page records the design decisions of the guideline compliance work. It groups them by layer. Each decision lists its rationale and the limits a caller can observe.

## Python API

### Abstract bases and protocols

`Basis` is an abstract base with six required operations. Custom bases must implement `n_bits`, `product`, `adjoint`, `weight`, `overlap`, and `conjugate`. Construction now fails when a subclass omits one of these hooks. The failure used to appear during compilation. It now appears when the incomplete basis is created. Built-in and test bases implement the full interface. `Basis` also has class-level annotations for `bits` and `n_units`. Runtime behavior is unchanged.

`AbstractPropagator` requires `apply_gate`. `apply_layer` and `apply_noise` are concrete hooks that a subclass may override. The base constructor does not call `set_noise` or `set_truncation`. It stores the state directly through a private helper. An overridden setter therefore cannot run before the subclass state exists.

`AbstractTerm` and `AbstractTermSum` define distinct term and container contracts. Some members stay concrete on purpose. `AbstractTerm.dagger` has a valid default for Hermitian terms. `AbstractTerm.from_bytes` is only needed for term file I/O. A subclass without file I/O can omit it. The hook then raises `NotImplementedError` when it is called.

`ZeroCutoffExtrapolator` keeps two abstract sweep hooks. `ZeroNoiseExtrapolator.build_noise` has a useful default and stays concrete.

`NoiseModel` and `Truncator` are nominal marker bases. The native models and truncators join them through `register`. They have no abstract member. A noise model must provide at least one supported hook family. It may provide more than one. Term-key damping takes priority over weight damping. No Python subclass can add a truncator type. The structural contracts `WeightDampingNoise`, `KeyDampingNoise` and `LayerDampingNoise` describe the noise hooks. `SweepablePropagator` describes what an extrapolator needs from a propagator. The generic `Propagator` and the named native propagators meet it without inheritance.

The optional `lower_<framework>_gate` hook of a basis is typed by the protocol `GateAdapter`. A basis without the hook raises `NotImplementedError` when a framework circuit is lowered. The hook is optional because `Pauli` and `Majorana` have built-in lowering.

`PauliCircuit` and `MajoranaCircuit` derive from `AbstractCircuit`. They gain `append`. Their `layers` and `rotations` behavior does not change. `AbstractSurrogateCircuit` holds the shared layer and parameter bookkeeping of the two surrogate circuits. Named constructors no longer bypass `__init__`. `AbstractRotation` and `AbstractCircuit` keep their shared concrete behavior and need no extra abstract methods.

### Construction

Construction stays direct through constructors and named constructors such as `from_file`. Circuit factories check generator and angle lengths before they build rotations. These value-like objects do not need a builder layer.

`Propagator` and `SurrogatePropagator` keep their keyword constructors. A private frozen configuration dataclass holds the settings. It checks cross-field rules when it is created. `set_noise` and `set_truncation` build a changed copy with `dataclasses.replace`. The copy is validated and compiled before the propagator adopts it. A failed change leaves the propagator unchanged. `SurrogatePropagator` no longer calls `__init__` again to change a policy.

`lower_framework` selects the framework through one table. An unknown framework name raises `ValueError`. The shared basis-class check lives in `propaq.basis`. Backend adapters reuse it. The shared initial-state and system-size checks live in `propaq.propagators._backend`. The propagator frontends call these checks.

Python module adapters cache callable factory objects. Their `__call__` and `from_file` entry points keep the documented construction forms. The factories are not Python classes. Code that calls `isinstance(factory, type)` on a factory is outside the construction contract. Each created propagator owns its compiled module and native state. Deleting the adapter releases its worker pool without waiting for cyclic garbage collection.

### Typing

The public functions of `propaq.basis`, `propaq.bits`, the built-in bases, the propagators, the circuits, the extrapolators and `propaq.hybrid` are annotated. The Pauli and Majorana term sum modules and circuit modules are fully checked by `mypy`. The configuration has no `ignore_errors` override for them. The only remaining override disables the `override` error code for `propaq._rust_core`.

The classmethod constructors of `PauliTermSum` and `MajoranaTermSum` annotate `cls` as `type[PauliTermSum[Any]]` and `type[MajoranaTermSum[Any]]`. This lets a constructor return the declared term type without a cast. Calls on the unparameterized class stay valid.

Six `# type: ignore` comments remain in the Python package. Each one has a comment that gives the reason.

### Compatibility notes

The following changes are visible to callers.

1. `Propagator` and `SurrogatePropagator` no longer keep the private attributes `_noise`, `_requested_clifford_frame` and `_options`.
2. A propagator subclass that overrides `__init__` is no longer used to rebuild the propagator after `set_noise` or `set_truncation`.
3. An observable without a system size raises `ValueError` with a clear message. Before, the failure came from deeper in the backend.
4. `lower_framework` raises `ValueError` for an unknown framework name. Before, the name was treated as Cirq.

## Compiler

`BuildOptions` is a frozen dataclass. It carries the `surrogate`, `clifford_frame`, and `generic` options of one compilation. It validates the option types and the cross-field rules in one place. The module cache key uses the record. `build` keeps its keyword signature and delegates to the typed `build_module` function. A derived variant uses `dataclasses.replace`.

The compiler has one backend, which is LLVM. A backend selector or an abstract code generator would have one implementation, so neither exists. The two LLVM entry points share `codegen.jit.jit_compile`. It replaces two copies of the target machine, optimization, and engine setup.

Two nominal contracts exist. `DynamicBitMasks` is an abstract mixin that requires `_api_call`. The term sum factory and the term streamer factory share the abstract `_FileReaderFactory`. A subclass selects the native reader and the base class adds the module identity. The xDSL pass `OptimizeAlgebraPass` keeps the `ModulePass` contract of xDSL. The other passes are pure functions on modules and stay functions.

The module adapter reads the compiled program through its typed fields. The ABI check uses `functools.cache`. A failed check is not cached. The symbolic probe in the program lowerer catches only `BasisCompileError`. The analysis probes in `compiler.passes` catch `KeyError` and `ValueError` from `_expand`. They treat these errors as the answer that a proof does not apply. The callers then keep the general path. These handlers are narrow and intentional.

The function `basis_kind` in `propaq.compiler.basis_kind` classifies a basis class as `"Pauli"`, `"Majorana"` or `"Custom"`. It is the single place for this test. The program lowerer calls it. The test uses identity, so a subclass of `Pauli` is `"Custom"`.

### Rotation cutoff contract

For binary numerical rotations, the emit cutoff applies to newly emitted branches. If both sine branches are below the cutoff, both are declined. If at least one branch is admitted, a below-cutoff partner can be retained when its key already exists. The cosine branch of a source term remains even when its coefficient falls below the cutoff. This path does not run a global coefficient sweep after the rotation. Initial terms are filtered before propagation. A later reclaim may remove retained coefficients.

The independent Python reference tests apply cutoff decisions to rotation pairs. Analytical tests cover the cutoff boundary and the partner behavior across one and four workers, including 65-unit terms. The golden thread-invariance test compares exact term counts and final live terms below the cutoff between one and four workers. It uses all non-heavy reference workloads. It also compares expectation values at strict tolerances. Separate 65-unit runtime tests compare direct rotations with the checked batch path. The historical Rust-generated golden data represents global post-gate pruning. It is not an oracle for this rotation policy.

General action tests keep their numerical comparisons. They also check the current full scan and post-merge pruning behavior. Assertions for the removed Rust source generator were replaced with LLVM and observable numerical checks. Existing row-capacity accounting and public inspection helpers were restored. The code does not restore the old support-mask optimization.

## Rust engine

This section covers the crates `core`, `surrogate`, `hybrid` and `bases`.

### Unsafe code

Unsafe operations have adjacent safety explanations. Public unsafe constructors document the caller obligations. The ABI forwarding helpers remain private. The standalone Rust plugin examples now document the context, buffer, and destruction contracts of their exported unsafe functions.

`BatchKernel::call` is a safe function. It takes slices and checks the key, generator and output lengths before it calls the kernel. The unsafe obligation is in `BatchKernel::try_new`. That function must receive a live function address. A short buffer returns `BatchLayoutError`. The engine treats it as a kernel failure.

`WorkerSlots` carries the lifetime of the slice it borrows. Its `take` method checks the index with `assert!` in release builds. It used `debug_assert!` before. The cache prefetch uses the safe `wrapping_add` and needs no unsafe block. `pin_current_thread` rejects a CPU index beyond `CPU_SETSIZE`.

### Errors and panics

Decoding of saved surrogate models returns `InvalidData` for truncated or corrupt bytes. It panicked before. `CompiledCoeff::deserialize` returns `io::Result`. Remaining `expect` calls state the invariant. Updated failure-bearing interfaces describe their error and panic conditions.

Numerical propagation writes completed gate events during the run. A recording error aborts the run. Earlier complete events remain in the log. Surrogate construction keeps its separate merge-event logger. The `write_phase_event` function returns an `io::Result`, so callers must handle write errors.

### Construction

Functions with many arguments take parameter structs. In `core` these are `ActionCall`, `ActionGate`, `Outbox`, `RowSelection`, `Rotation` and `EmitPlan`. `surrogate` has two `BuildInputs` types. External plugin ABIs and public Python keyword signatures retain documented argument-count exceptions. The plugin trait methods `factor_batch` and `keep_batch` are implemented in `crates/python`. The symbolic builder and the Python extension use the same input record.

Rust `RunInputs` keeps its public fields and literal construction. Gate observations use an additive `GateHook::on_gate_record` default method. This keeps existing callers valid.

The prepared fold cache keeps its three valid states in nested optional values. This form does not need a construction hierarchy.

### Visibility

Existing public Rust exports retain their visibility. The review restored 167 exports that the interrupted refactor had narrowed. Public storage inspection helpers also remain available outside tests. The row-capacity accounting test keeps its original assertion. New implementation helpers stay private where callers do not need them. The generated basis files keep specific lint exceptions for generated code shapes.

## Native boundary

### Plugin loading and ownership

The `plugin` module in `propaq-python` holds the shared steps to load a native noise or truncation library. It owns the library, resolves the required and optional symbols, and checks the ABI version and the dependency mask. It also creates the plugin context. `PluginContext` owns the context and the library together. Its destructor calls the plugin `destroy` function before the library unloads. The `Send` and `Sync` implementations exist only on this type. Their safety comments name the ABI rule that makes concurrent calls valid. `NativeNoiseModel` and `NativeTruncator` do not repeat these steps. The error types and messages stay the same. One message now uses a full stop in place of a semicolon.

Native noise handles own shared references to their plugin library and context. The handle is cloneable and not copyable. Each clone keeps the resources it needs until it is dropped. A Rust caller must clone a `NativeNoiseHandle` to create another owner.

### Run parameters and the interpreter lock

Run functions take parameter structs. `CircuitRun`, `RunOutputs`, and `ProgressSettings` replace argument lists of 16 to 18 items. `BasisRun` replaces the long argument list of `run_basis_with_logger`. The unused wrappers `run_circuit` and `run_basis` are removed. Python signatures keep their `too_many_arguments` allowance with a comment, because Python callers pass these arguments by name.

Long Rust-only work releases the interpreter lock. This includes term file save and load and the hybrid MPS contraction.

### Compiled code descriptors

Compiled executable descriptors keep unsafe constructors. Rust callers must provide the required pointer, layout, and lifetime guarantees. The Python boundary checks dimensions and nonzero addresses and retains the executable owner. A builder cannot prove the machine-code ABI or the executable lifetime.

`RunConfig::set_batch_kernel` is an `unsafe fn` with a `# Safety` section. The private Python method `_set_batch_kernel` and the public `CompiledBasis` constructor accept function addresses from Python. They reject null addresses and inconsistent layouts. A nonzero address that does not point to a function with the declared ABI is not memory safe. Only the compiler front end may call them. The class documentation records this limit. Batch callbacks pass raw pointers to the plugin. The length checks that guard those pointers are `assert_eq!` calls. They run once per batch and not once per term. A release build keeps them.

### Compiled-code boundary and batch kernels

Compiled descriptors are built with `try_new`. The constructor rejects null addresses, inconsistent dimensions, and a missing action. The Python boundary maps these errors to `ValueError`. A constructor cannot prove that a nonzero address is a function with the declared ABI. An opaque handle does not remove this limit, because Python code can forge a capsule through `ctypes`. A full fix needs Rust to own the JIT module. This is a larger design change and is not part of this review. The compiler front end stays the only supported caller, and the descriptor keeps the JIT owner alive.

A batch kernel follows the same rule through `BatchKernel::try_new`.

Native noise and truncation plugins receive a borrowed `BatchView`. The view checks the key buffer length once per batch. The trait documents the length contract for the output slices. Tests cover the plugin loader errors for a missing symbol, a create function without a destroy function, and a bad ABI version.

`Mps` and `MpsTensor` keep their fields private. Callers use accessors and the validating constructor.

The general surrogate model does not keep the compiled descriptor. It holds only a scalar program, so no JIT owner must outlive the build call.

Oversized term widths and a missing real angle in a compiled action return errors and no longer panic. The Python layer raises `ValueError` and `RuntimeError`.

## Documentation

The prose review applies the project ASCII and punctuation rules. Parser syntax stays intact. This includes Google-style `Args:` sections, mkdocstrings options, code, tables, mathematics, citations and exact legal notices. Automated scans support the review. They do not certify controlled-language vocabulary or every statement in every source file.

Historical test counts in the LLVM migration page carry their date. They are not the current baseline. Links from the documentation tree to files outside it use repository URLs, so that a strict documentation build has no unresolved target.

## Validation limits

1. The ASD-STE dictionary was not available. No formal controlled-language check was run. The changed prose follows the written rules of the documentation guide. A script scanned it for non-ASCII characters, semicolons, colons and the banned word.
2. The prose scan covers Python docstrings, comments and Markdown. It does not certify the prose against a formal language standard.
3. MkDocs and mkdocstrings are unavailable in this environment. A strict MkDocs build was not verified. The hook no longer suppresses missing-type and signature warnings. Checks ran on Linux with Python 3.12 only. Python 3.11 and other operating systems were not tested.
4. `tests/compiler/test_generic_scaling.py` collects without exclusions. It must
   remain part of the full test run, including its numerical and logging regressions.
5. Optional Cirq, quimb and other dependency paths can be skipped by the configured tests. The notebook check validates API references. It does not execute all notebook cells.
6. The Julia toolchain and the typos checker were unavailable. The seven Julia plugin examples remain unverified. C plugin examples received syntax checks, which do not constitute a formal C safety review.
7. Python sources parse under Python 3.11 grammar. This is a syntax check and does not replace execution on Python 3.11.


## Further boundary fixes

The review found defects beyond the construction refactor.

- LLVM true division now preserves a real result for integer operands. Boolean arithmetic promotes values to integers before arithmetic, ordering and negation. Integer mask conversion detects overflow instead of truncating upper words.
- Direct module construction uses the same validated options as the public compiler entry point. Batch calls reject noninteger key words and nonfinite angles before calling native code.
- Python expansion construction validates basis identity and unit counts independently. Empty expansions keep explicit metadata when terms are combined.
- Mutable and custom Qiskit instructions do not share decomposition cache entries by name. Immutable standard gate cache entries include their concrete class.
- Python symbolic parameter records retain the framework-specific parameter type. Parameter indices reject negative values, booleans and nonintegers at construction.
- Native executable owners participate in Python garbage collection. Clearing a cycle drops callback tables before releasing their executable owners. Plugin policy reuse retains the supplied context instead of creating another context.
- Native term containers reject mixed system sizes before changing a populated sum. Empty containers still adopt the first term size. Construction, addition, assignment, merge and streaming share the same check.
- Term readers reject inconsistent and overflowing headers and report truncated records. Empty native readers defer key-buffer allocation. Real writers reject complex coefficients before consuming a record slot and propagate final flush failures.
- Saved surrogate models validate global operand order, parameter ranges, term roots and trailing data. Validation occurs after the shards are joined because shard operands use global indices.
- Hybrid contractions reject zero and nonfinite normalization and keys that act beyond the MPS. Local table and tensor dimension products are checked.
- UCJ evaluation handles empty one-body and two-body contribution groups. A zero or nonfinite retained norm raises an error before energy normalization.
- Native plugin direct calls accept custom basis kind 2, which matches the engine path. A custom plugin must understand the key layout of that basis.
- Tableau construction rejects rows beyond the storage width. The initial partition frame permits one-bit bases until the runtime descriptor sets the exact frame width.

Each numerical change has an analytical, independent-reference or failure-mode regression. The rotation cutoff policy described above is retained.

## Rust migration notes

Python call signatures retain their documented forms. Invalid inputs can raise earlier than before. Real Pauli and Majorana term-sum factories now reject any nonzero imaginary coefficient instead of discarding it.

Several Rust interfaces change to enforce construction and ownership contracts.

- Executable descriptors use checked `try_new` constructors. A valid address and its lifetime remain a caller obligation.
- `CompiledBasis::core` is unsafe because every cloned callback table must retain the Python executable owner.
- `NativeNoiseHandle` is cloneable and no longer copyable. Each clone retains the plugin context and library.
- `SparseRows::new` and the legacy stored `TermSum::new` return a result for unsupported widths.
- `KeyedFactors` uses `try_new` instead of public field construction. Keys must be strictly ordered and each factor list must be nonempty.
- `Mps` and `MpsTensor` dimensions use read-only accessors. Checked construction keeps dimensions consistent with storage.
- `CompiledCoeff::deserialize` and phase-log writing return results. Callers must handle read and write failures.
- Action invocation uses `ActionCall`. Scanning uses `Outbox`. Surrogate builders use `BuildInputs`. Python binding orchestration uses `CircuitRun`, `RunOutputs` and `ProgressSettings` in place of the removed long-argument wrappers.

These are source-level Rust migrations. The plugin C ABI and Python constructor keyword names are retained.

## Architecture assessment

Validated direct constructors and named factories remain the default. Frozen options hold cross-field compiler rules. Owned plugin contexts use RAII and shared ownership when more than one policy or run retains them. Borrowed parameter records group data that travels together across a boundary.

The basis family and circuit families use abstract base classes for required project-owned behavior. Structural noise hooks and external framework adapters use protocols. Compiler passes remain functions where they have no independent state. There is one LLVM backend, so an abstract backend factory would add an unused dispatch layer.

The review retained these patterns because they express current ownership and dispatch needs. It did not add builders to simple term values or introduce another compiler backend.


## File review record

The [source audit record](source_audit.json) lists each source and configuration file with its content hash and review method. Implementation reviews, targeted generated-code reviews, test validation and syntax checks are distinct methods. A test-file entry does not assert that optional dependency tests ran. The record is not a line-by-line or formal language certification.

The Python package and Rust workspace received construction, interface and error-path review. Operational benchmark modules now put profiling and file-writing work behind entry-point guards. The profiler resolves its workload directory relative to the checkout. Both summary commands were exercised on copies of archived records in a temporary directory. Existing benchmark results were retained.

No new speed comparison or AMR allocation was run for this compliance work. The release extension used for functional checks was built for the local `znver2` target. This does not validate portable wheel performance or another CPU target.


## Verification

Checks ran on Linux with Python 3.12 and Rust 1.100. The extension was rebuilt in release mode. The final wheel was also imported from an extracted wheel directory outside the checkout. An analytical compiled expectation and rejection of a mixed-size native term both passed there.

| Check | Result |
| --- | --- |
| Python suite against the final release extension | 1337 passed and 32 skipped |
| Python coverage threshold | Passed, with 85 percent reported |
| Rust workspace tests with default features | 304 passed |
| Workspace Clippy with all targets and all features | Passed with warnings treated as errors |
| Workspace rustdoc | Passed with warnings and missing public documentation treated as errors |
| Python binding build without default features | Passed |
| Rust and Python formatting | Passed |
| Ruff, including explicit operational Python files | Passed |
| mypy for the Python package | Passed for 88 source files |
| Published notebook API references | 15 notebooks passed |
| Standalone Rust plugin examples | All 9 passed strict Clippy |
| C plugin examples | All 9 passed strict C11 syntax checks |
| Slurm scripts | All 4 passed Bash syntax checks |
| Dirac and reduced Hubbard examples | Passed independent numerical comparisons |
| Archived benchmark summary commands | Both passed on temporary copies of their input records |

An attempted Rust test run with all features fails to link when the PyO3 `extension-module` feature disables libpython linking. Default-feature workspace tests and the all-feature Clippy check pass. The strict MkDocs build, optional Julia examples and the other limits listed above remain unverified.
