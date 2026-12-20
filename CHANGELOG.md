# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Native `PauliString` and `MajoranaMonomial` algebra operations use the shared
  LLVM compiler and retain its executable descriptor during calls.

- Generic LLVM values for bounded numeric expansion groups, with exact
  intermediate compaction and one buffer materialization callback.
  Existing direct numeric kernels keep their previous lowering.
- Optional thread-local Runtime API counters for diagnostic Rust builds.
  Generic engine benchmarks can record hardware counters, sampled stacks,
  allocation requests, and raw IBS memory latency at gate boundaries.
- Local qubit depolarization as an xDSL and LLVM compiled policy, with an
  explicit replacement probability and Pauli basis validation.
- Compiled policy definitions for noise and truncation. Python policy methods
  use the shared xDSL frontend and compile to LLVM. The policy API includes
  full-width term keys, explicit counters, and scalar and batch evaluation.
- Basis classes enforce all six required term operations. Generator and angle
  factories reject lists with different lengths.
- Cache traced xDSL modules across propagator construction and share fold masks
  across partitions. Proven binary rotations use a scalar LLVM sign entry point
  with direct Rust coefficient updates and XOR routing, including claim drains.
- Release compiled propagator worker pools promptly instead of retaining them
  in per-instance Python class cycles until cyclic garbage collection.
- CPU-selected BMI2 mask packing and portable fallbacks in LLVM kernels.
- LLVM batch actions using structured IR generation, with the existing Rust
  storage, indexing, routing, and truncation engine.
- A historical xDSL migration plan documenting the IR replacement proposal and
  its initial validation gates.
- A guarded, serial runner for example scripts and notebook cells, saving logs
  and executed notebooks under `target/examples`.
- Fixed complex generator phases on rotations, enabling Dirac G-plus and G-minus
  actions in numerical and symbolic propagation through one compiled algebra.
- Surrogate noise channels, including expansion-valued basis noise and empty layers,
  sharing numerical layer order and truncation semantics.
- Direct framework lowering to public circuits, with optional basis-defined
  `lower_qiskit_gate` and `lower_cirq_gate` adapters.
- A particle-sector Hubbard validation example with complex hopping and an
  independent fixed-particle matrix reference.
- Complex expansion-valued surrogate actions on the shared general scalar tape,
  with frequency grading, expression sharing, complex readout, and model
  persistence. Symbolic angles cannot determine keys or control flow.
- `PROPAQ_BUILD_MEMORY_MIB` sets the default RSS limit for the standalone memory
  guard used by development and benchmark commands.
- Scalar class constants and independent `n_state_bits` layouts for custom
  bases, including packed multi-bit qudit reference states.
- Noise and truncation setters on the generic propagator, supporting the
  existing noise and cutoff extrapolators.
- Instance-based surrogate builds with `Parameter` angles, numerical circuit
  binding, and symbolic Qiskit/Cirq lowering through the public basis API.
- A checked real two-branch rotation specialization derived from `conjugate`,
  with an explicit `clifford_frame` capability for binary Hermitian XOR bases.
  The public tableau option falls back to general actions when noise or
  truncation is configured.
- `BasisNoise(strength)` runs an optional compiled `noise(self, strength)` method
  once per layer. Noise actions can mix basis terms through the shared routing,
  merging, truncation, logging, and persistence mechanisms.
- Adaptive overflow storage uses direct row-indexed keys for mostly-overflowed
  operators and returns to sparse storage when their overflow share falls.
- Affine index masks are derived directly when the IR has a supported transpose,
  with the proven per-bit probe retained as a fallback.
- Alternating projection counts and tests fuse with compatible bitwise operations,
  avoiding packed temporary masks in actions, weights, and overlaps.
- Guarded action benchmarks compare independent native and compiled builds
  across key widths, circuit sizes, and worker counts, validating expectations
  and live term counts before reporting timings.
- Generic actions support float64, float32, and complex128 coefficient storage.
  Pauli and Majorana default to float64 and promote complex observables.
  real storage rejects imaginary inputs and action coefficients.
- Compiled actions cache generator and angle values per gate, with shape and
  integer-bound checks before hoisting. Proven binary rotation folds use the
  inverted index. General actions retain full row scans.
- Word-level mask slicing and interleaving, with portable and BMI2 paths.
- Instance-method algebra compiler. It uses typed control-flow IR and streaming
  emission lowering, with cached LLVM kernels for `product`, `adjoint`, `weight`,
  `overlap`, and `conjugate`, with optional `keep` and `noise_key` methods.
- `propaq.bits.BitMask` preserves logical width and supports cross-word shifts,
  slices, parity scans, interleaving, and submask iteration. Sized masks infer
  `n_units`. Integer masks require it as a keyword-only argument.
- `propaq.bases.Pauli`, `Majorana`, and `Dirac` use the instance-method API.
  Dirac includes canonical expansion-valued multiplication and interacting
  gate actions from `arXiv:2611.32902`.
- `Circuit`, `Rotation`, `Expansion`, and a basis-independent `Propagator`
  connect the new API to backend storage, routing, noise damping, truncation,
  logging, term persistence, and streaming.
- Compiled actions can emit arbitrary expansions through the shared Rust
  engine without requiring commutation characters or Clifford frames.
- Hybrid MPS contraction accepts instance-based observables. Bases supply
  local matrices and can customize tensor labels and phases for fermionic
  strings.
- Cirq circuit lowering is available through the instance-based propagation API.
- Linux/WSL memory guards for compiler builds and development commands,
  with aggregate RSS monitoring and bounded Cargo parallelism.
- Hypothesis in the development extra so the existing property tests run
  after installing development dependencies.
- `hybrid_expectation_value(..., basis=module)`. Hybrid MPS contraction works for any
  basis with per-unit local matrices (`LocalTable`).
- Term file format v2. It uses a versioned header, basis id, and complex coefficients.
  Legacy files are still read.

### Fixed
- Term-file readers reject retired test-run basis fingerprints. The registry
  retains the current Pauli and Majorana fingerprints for native interoperability.
- Restored the standalone process-group memory guard used by tests, examples,
  and development benchmarks. It does not depend on the compiler package.
- Bound general-action input batches to 4096 source rows and exchange emission
  buffers without copying their records. This reduces temporary memory and
  processing time for large operators across compiled bases.
- LLVM integer true division, boolean arithmetic and mask-to-integer overflow
  now preserve the public numerical contracts.
- Native term containers reject mixed system sizes before changing a populated
  sum. Real Pauli and Majorana term-sum factories reject imaginary coefficients.
- Mutable Qiskit instructions with the same name keep separate decompositions.
- Compiled owners participate in Python garbage collection. Bound policy reuse
  retains its parameters and state.
- Term files and saved surrogate models validate their dimensions and references.
  File writers and gate loggers propagate final flush failures.
- Hybrid and UCJ expectations reject zero or nonfinite normalization. Empty
  Hamiltonian contribution groups are valid in UCJ evaluation.
- Generic one-bit bases can initialize partition frames at machine-word boundaries.
- Rotation references use independent pair algebra and preserve the current
  branch-admission cutoff policy. Archived golden data is retained.
- Existing Rust exports and storage inspection helpers retain their visibility.
  The review in `docs/architecture/compliance.md` records the remaining
  Rust construction and ownership migrations.

### Changed
- Agent rule files now live under `rules/` and use `_RULES.md` names.
- Native term multiplication and commutation require equal system sizes.
  The first algebra operation compiles the Python basis for that size.
- Advance the internal compiled runtime ABI to `2.22`. Rebuild matching native
  extensions and restart existing Python processes after this change.
- Reduce intermediate expansion copies in the shared compiled runtime.
  Scaled callback results use direct output construction. Emission moves terms
  when row handles expire. Key words use bulk slice copying.
- The generic engine builds large initial stores on their owner workers.
  Short keys emitted by LLVM actions remain inline until public readout.
- Runtime term sums use dictionary key uniqueness during bulk construction.
  This removes the repeated search through previously inserted terms.
- Removed the shared-library policy extension and its C, Rust, and Julia
  examples. Use `CompiledNoise` and `CompiledTruncator` definitions instead.
- Basis compilation now lowers verified xDSL to LLVM and uses the shared runtime
  descriptor without generating per-basis Rust source. Numerical actions retain
  fixed-kernel fast paths. All symbolic actions use the general scalar tape.
- Replaced the custom algebra tree and JSON compiler artifacts with verified
  xDSL SSA modules, typed operations, native attributes, and readable assembly.
  Numerical and symbolic kernels share the xDSL frontend and analysis passes.
- Verified xDSL modules compile in memory. LLVM programs are reused by basis,
  system size, and target fingerprint.
- Raised the minimum Python version to 3.11 and pinned xDSL 0.79.0.
- The guarded example runner limits allocator arenas and global library thread
  pools so LLVM and chemistry libraries fit the existing address-space ceiling.
- Notebook comparisons now assert persistence, streaming, batch evaluation,
  representation agreement, and dense-reference results. Tutorial workloads use
  smaller worker pools and a bounded molecular comparison.
- Organized Python circuits, backend conversion, and propagators into their
  owning packages. Framework adapters, compiler passes, and code generation use grouped packages.
- Consolidated compiled runtime exports, term exports, and rotation definitions,
  removing the redundant wrapper modules and updating examples and imports.
- Reorganized the Rust workspace into `core`, `bases`, `surrogate`, `hybrid`,
  `python`, and `ext`, separating PyO3 bindings from pure Rust algorithms.
- Built-in numerical runners compile in the pure Rust algebra crate, reducing
  the native binding compilation unit without adding dispatch per term.
- Consolidated native and JIT streamers, surrogate bindings, circuit lowering,
  execution configuration, expansion operations, and phase-event logging.
- Replaced flattened core exports with algebra, engine, storage, policy, and IO
  namespaces. Compiled bases use the shared Python boundary crate.
- Separated optional binary rotation and Clifford capabilities from general
  basis actions, retaining static dispatch and independent Weyl references.
- Python fallback propagation uses live-term floors for initial and noise
  cutoffs and removes zero coefficients after merging.
- Saving public expansions follows the basis coefficient dtype and promotes
  complex observables, matching numerical propagation storage choices.
- Native stub generation includes compiled runtime classes and filters
  unexported classes.
- Built-in term-file identities normalize registered IR hashes for both native
  and compiled declarations, preserving native/JIT file interchange.
- Numerical and symbolic JIT builds retain Pauli and Majorana basis identities
  when invoking key-aware Python and native policies.
- Reduced the default development memory guard to 1500 MiB and its
  virtual-memory ceiling to 4 GiB at that budget, retaining stricter limits.
- General expansion accumulation promotes to indexed merging for larger
  expansions. Final symbolic readout compilation shares scalar subexpressions
  automatically.
- Noise-only updates respect standard cutoff policies, including
  live-term floors after merging duplicate initial terms.
- Initial observable truncation respects the live-term floor. Storage sizing
  uses the declared key layout and proven weight bounds, retaining adaptive
  overflow storage for general algebras.
- Rewrote the Weyl notebook around the instance-based IR and JIT backend,
  with dense checks and demonstrations of shared propagation features.
- Complex coefficient rotations reuse cached trigonometric factors and support
  Clifford deferral alongside float32 and float64 storage.
- Pauli and Majorana wrappers and surrogate propagators use the same compiled
  Python basis definitions and shared runtime as custom bases.
- Numerical, symbolic, and tableau compilation variants share term-file
  identities. Built-in identities recognize the new IR hashes.
- Cached gate masks with proven widths store their words and reconstruct their
  metadata from the gate layout, allowing redundant width checks to disappear.
- Pauli and Majorana actions emit real rotation signs from the integer exponent
  shared with their product methods. Majorana generator prefix parity is cached
  per gate.
- Action row and emission callbacks inline into the backend scan, removing
  per-term call boundaries and allowing gate values to remain outside the loop.
- Mask primitives and scalar algebra helpers inline at their call sites so
  constant shifts and projections specialize to word operations.
- Streaming emission forwards unscaled coefficients without multiplying by one.
- LLVM kernels target the host CPU and are cached in memory using basis, system
  size, compiler pipeline, and target identity.
- Lossless action cleanup checks zero coefficients without computing a norm.
- Removed the checked-in `propaq/_vendor` mirror and its sync script.
- Nested guarded commands share the outer memory guard's process group and
  budget.
- Compiled action propagation accumulates contributions to an existing source
  key in place and keeps the index when every merged term survives.
- The top-level `Basis` now represents an immutable operator term with ordinary
  instance methods.
- Compiled-action expectations combine complex overlaps with complex coefficients
  before returning a real result. Non-negligible imaginary results raise an error.
- `NOTICE` lists the current monoprop-derived source files.
- Dead code removed. `TermBasis` in `propaq-core` now holds storage only
  (word planes, stride, weight of a row). The algebra methods that only tests
  used are gone (`commutes`, `product`, `trace`, `local_word`, `*_at_word`,
  `*_sparse`), as are `AbstractTerm::{commutes_with, matmul_internal,
  trace_with_diag_state}` and the unused `hashbrown` dependency.
- `PauliString.commutes_with`, `@` and `trace_with_diag_state` (and the
  `MajoranaMonomial` twins) call the traced programs. Results are unchanged.
- Native storage codecs live in `propaq_python::builtin`. Their algebra
  operations use owner-retaining descriptors from the shared LLVM compiler.
- `PauliPropagator` and `MajoranaPropagator` run the traced programs. The
  hand-written `PauliAlgebra` and `MajoranaAlgebra` are removed. The Python API
  is the same.
- The surrogate run loop is the core run loop (`crates/surrogate/src/engine.rs`
  is removed).

### Removed
- Legacy term-file tests, their binary fixtures, and their fixture generator.
  Current-format tests use in-memory terms and temporary files.
- The unused `generic` compilation option and the unreachable real-only
  surrogate path. All symbolic runs use the complex scalar tape.
- An unused LLVM width helper, query-address alias, module factory wrapper,
  and the emission-lowering pass that the LLVM compiler does not call.
- Unused fixed-action and scalar helpers, the uncalled static surrogate
  builder and its fallback branches, and the unused direct `smallvec`
  dependency in the Python bindings.
- Unregistered native propagation adapters, typed raw-codec scaffolding, and
  Rust value helpers used only by the removed source generator.
- The separate real-only symbolic coefficient graph, surrogate builder, and
  evaluator. Symbolic propagation uses the shared complex scalar tape.
  Surrogate construction, evaluation, and reporting now have separate modules.
- Generated native Pauli and Majorana algebras, their separate Rust runners,
  and the `propaq-bases` crate. Dense algebra checks now run through the Python
  term API and its compiled kernels.
- Mixed `propaq.runtime` and top-level surrogate implementation modules. Public
  circuits and propagators now live in their respective packages.
- Separate Pauli/Majorana binding crates, unused layout converters and absorption
  wrappers, obsolete sparse-row mutation machinery, and character-table propagation.
- Unused storage constructors that assumed two key bits per unit or two key
  positions per unit of weight. Storage uses declared layouts and proven bounds.
- Prototype `propaq.tracer` DSL, its surrogate adapter, and its separate Rust Z4
  implementation. Custom bases use the instance-method compiler. File, wheel,
  dense algebra, propagation, surrogate, and hybrid checks exercise that API.

## [0.1.5] - 2026-09-08

### Added
- Change abstract propagator from boilerplate to a functional interface.
- `DictTermSum`, a reusable dict-backed `AbstractTermSum` for a Python-defined
  basis, with real coeff term I/O
- `AbstractTerm` gained `n_units`, `trace_with_fock_state`,
  and concrete `dagger`/`words`/`from_bytes` defaults.
- `AbstractRotation` and a minimal `AbstractCircuit`, in `propaq.circuits`.
  `PauliRotation`/`MajoranaRotation` are now `AbstractRotation` subclasses.
- `resolve_truncation`/`ResolvedTruncation` in `propaq.truncation`, the
  Python facing interpreter for truncators.
- `PropagationResult` (Rust) can now be constructed directly from Python.

### Changed
- The qudit Weyl-Heisenberg custom-basis notebook now uses the new
  abstract interface.

## [0.1.4] - 2026-09-01

### Added 
- Pre-commit hooks for `ruff`, `mypy` and `cargo` formatting. 
- Added `examples` extra for installing required dependencies for running the example notebooks.
- Added more documentation for logging semantics. 
- Overridden `isinstance()` on the public truncation wrapper classes to match Rust instances.

### Changed 
- Moved `ffsim` from a required runtime dependency to an extra for Windows compatibility. 
- Updated wheels to use appropriate Rust flags for each platform. 
- `GateNoiseModel` can now be subclassed directly, defining the appropriate methods.
- Extrapolators now allow for custom noise models and truncators to be swept instead of the hardcoded ones.
- Added `terms_gained` to logging to track the number of branches created at each gate.
- Updated CI to execute notebooks prior to building the documentation.
- Renamed `map_terms` to `terms` in `GateEvent`.
- Renamed `avg_ms_per_gate` to `ms_per_gate` in `GateEvent`.
- Renamed `SurrogateFlushEvent` to `SurrogateMergeEvent` and updated the corresponding fields in `LogParser`.
- Changed `truncation_range` to `min_terms` in `TruncationPolicy` and `FrequencyTruncationPolicy`.

### Fixed 
- A bug in occupancy reporting for the hot loop.
- Stale logging events in all propagators.
- Pin `quimb` to `<1.15` in the `hybrid` extra to avoid breaking QASM parsing.
- Surrogate propagator `GateEvent`/`SurrogateMergeEvent.gate_idx` now starts from 0, matching the numerical propagators and the documented convention.

### Removed
- Removed references to `_rust_core` outside the source code.
- Removed `TermBudget.max_terms` as it was only used in the previous propagation architecture. 
- Removed `MonomialBudget` as it was only used in the previous propagation architecture.
- Removed `GateEvent.outbox_terms` as it was always hardcoded to `0` and not meaningful.

## [0.1.3] - 2026-08-12

### Added 
- Term-aware truncation and noise rules through compiled policies.
- A notebook demonstrating the use of `AbstractPropagator` with a custom basis, namely the Weyl-Heisenberg group for qudit systems.

### Fixed 
- Parameter ordering issue in `TermBudget` and `MonomialBudget` 

### Changed 
- Rust backend now uses a sparse list representation with a transpose view for efficient anticommutation checks.
- Progress bar is now routed through the engine rather than a direct call to `tqdm`. 
- Documentation is now generated with mkdocs.

## [0.1.2] - 2026-07-31

### Added
- Arbitrary Qiskit gate support in `PauliCircuit.from_qiskit`, `MajoranaCircuit.from_qiskit`, `SurrogatePauliCircuit.from_qiskit`, and `SurrogateMajoranaCircuit.from_qiskit`. Gates outside the native rotation basis (`xx_plus_yy`, `p`, `rz`, `rx`, `ry`, `cp`, `x`, `swap`) are now decomposed via Qiskit's transpiler into that basis instead of raising, via a new shared dispatch module `propaq/circuits/_gates.py`. Emits a `UserWarning` naming the gate and the resulting rotation count, since decomposition cost varies a lot by gate.
- `rx`/`ry` added to the native rotation basis, closing the basis under Qiskit's standard ZXZ Euler decomposition and letting the transpiler-based fallback reach essentially any 1- or 2-qubit gate, and multi-qubit `UnitaryGate`s, without it.
- Random-Qiskit-gate test coverage now includes `tests/circuits/test_arbitrary_gates.py`, `tests/propagator/test_loschmidt_random_gates.py`, and random-arbitrary-gate coverage in `tests/circuits/test_surrogate_from_qiskit.py`.
- Optional Cirq support mirrors the Qiskit architecture. It adds `from_cirq` to `PauliCircuit`, `MajoranaCircuit`, `SurrogatePauliCircuit`, and `SurrogateMajoranaCircuit`. Install the `cirq` extra with `pip install propaq[cirq]`.
- Persistent, open-addressed hash table for merging
- Hybrid Schrodinger-Heisenberg simulation of expectation values via `hybrid_expectation_value`.
- Custom gate registry for user-defined gates, with internal validation against native decomposition.

### Fixed
- `MajoranaTermSum._xx_plus_yy_terms`'s relative sign between its two Majorana monomials was computed with period 2 in the qubit gap (`1 if d % 2 == 1 else -1`), but the correct sign (from reordering the JW string into canonical bit order) has period 4. This gave us the wrong sign for `XXPlusYYGate(theta, beta)` on non-adjacent qubits with `beta != 0` at gaps `d % 4 in (2, 3)`.
- `MajoranaTermSum.from_swap` had the analogous bug, but distributed differently across its three monomials.

### Changed
- Add hydrogen chain benchmarks and remove old stale benchmarks.
- `.github/workflows/benchmarks.yml` runs the ASV Python benchmark job on every PR push, instead of only when the PR is labeled `benchmark`. The Criterion Rust job also runs on every push to `main` for post-merge tracking, as well as when its existing PR label is set.

## [0.1.1] - 2026-06-29

### Added 
- Added timing information to logging output, which prints the average time taken for each gate application and the total time taken for the truncation.
- Updated README.md with `initial_state` parameter in the `expectation_value` method of `MajoranaPropagator` and `PauliPropagator` classes, replacing the deprecated `fock_state`.
- `qiskit_gate_idx` field in JSONL log output for both `gate` and `truncation` events. Each event now reports the index of the originating Qiskit gate so log data can be mapped back to specific positions in the source circuit. Multiple propaq rotations that expand from a single parameterized Qiskit gate share the same `qiskit_gate_idx`. Circuits not constructed via `from_qiskit` emit `null` for this field.
- Test suite for logger/log-parser integration under `tests/log/`, covering Qiskit-sourced circuits, truncation events, and directly constructed circuits.
- `to_sparse_pauli_op()` method on `MajoranaTermSum` and `PauliTermSum` to convert back to a Qiskit `SparsePauliOp`. 

## [0.1.0] - 2026-06-27

### Changed
- BMI2 PEXT optimization for `compress_to_qubits` in `MajoranaMonomial`, we can use `_pext_u64` via runtime CPU feature detection, extracting qubit bits from mode bitsets in ~2 instructions per 64-qubit word instead of a scalar bit-loop. Falls back to the scalar path on non-BMI2 hardware. 
- Replaced XOR-fold `partition_key` with FxHash in `MajoranaMonomial` and `PauliString`. The XOR-fold produced high collision rates for large workloads, permanently pinning terms to the same partition regardless of thread count.
- Parallelized `initialize_from` in `AbstractPropagator`. A sequential pass buckets each term by its owner partition, then each Rayon worker fills its own `FxHashMap` in parallel. Each worker first touches its own map, which helps with NUMA locality.

## [0.1.0] - 2026-06-26

### Added 
- `WeightCutoffExtrapolator` and `CoefficientCutoffExtrapolator` classes implementing Zero-Cutoff Extrapolation (ZCE) by sweeping weight and coefficient truncation cutoffs respectively, then fitting with a user-supplied function via `scipy.optimize.curve_fit`.
- `ZCEResult` dataclass holding the extrapolated zero-cutoff value, the sweep data, and the fit parameters and covariance matrix.
- `noise` property and `set_noise()` method on `AbstractPropagator`, `MajoranaPropagator`, and `PauliPropagator` to allow dynamic swapping of the noise model between runs.
- `truncation` property and `set_truncation()` method on `AbstractPropagator`, `MajoranaPropagator`, and `PauliPropagator` to allow dynamic adjustment of truncation policies during propagation.
- Test cases for `WeightCutoffExtrapolator` and `CoefficientCutoffExtrapolator` classes to validate their functionality and ensure correct extrapolation behavior.
- Example notebook demonstrating the usage of ZCE on a hydrogen chain.

### Changed 
- `AbstractPropagator` abstractmethods for consistency with concrete implementations.
- Register `PauliPropagator` and `MajoranaPropagator` classes as subclasses of `AbstractPropagator` to enforce the implementation of required methods.
- `noise` and `truncation` constructor parameters in `MajoranaPropagator` and `PauliPropagator` stubs now use concrete types (`UniformNoiseModel | GateNoiseModel | None` and `TruncationPolicy | None`) instead of `object | None`.
- `GateNoiseModel.apply_noise` stub now accepts `MajoranaTermSum | PauliTermSum` instead of `object`.

### Fixed
- Renamed `fock_state` parameter to `initial_state` in the `expectation_value` method of both `PauliPropagator` and `MajoranaPropagator` classes for API consistency for use in Zero-Cutoff Extrapolation (ZCE) and Zero-Noise Extrapolation (ZNE) methods.
- Fix `ZeroNoiseExtrapolator` typing and docstring to match `ZeroCutoffExtrapolator` for consistency.

## [0.1.0] - 2026-06-22

### Added
- Started tracking changes in the project. 
- Added initial implementation of the `propaq` library, including core functionalities and basic features.
