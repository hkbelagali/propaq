# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - Unreleased

### Added

- Added a documentation website with a full-page simulation background,
  light and dark color maps, gradient icons, and frosted panels.
- Added architecture diagrams and a mean-field quantum fluid tutorial.
- Added configurable qudit Weyl strings through `Weyl.for_dimension(d)`.
  There is no default dimension. Even, odd, and composite dimensions are supported.
- Added a benchmark suite and a documentation page with its results. The suite times
  propaq from version 0.1.2, the Rust crates, and other propagation packages.

### Changed

- Replaced the previous propagation engine with a partitioned hash engine.
  Numerical and surrogate propagation use the same partition and routing architecture.
- Outboxes route emitted contributions to the partition that owns each key.
  Partitions merge equal keys before applying coefficient cutoffs.
  Terms use partition-local storage, and partitions share emitted-term buffers.
- Rotations read commutation flags of two bytes for each term instead of all keys.
  The flags cover a block of 16 gates, and new terms get their flags from the terms
  that they come from. The engine does not use the flags if gates change many terms,
  if a gate has no commutation mask, or if the run uses the Clifford frame.
- Increased the largest number of partitions from 256 to 1024 for large operators.
- Integrated compiled basis actions and the Clifford frame with the replacement engine.
  Named and generic propagators use the same backend.
- Extended closing run records with visited-term counts, thread load, partition
  statistics, and timings for scatter, gather, and combined gate passes.
- Reorganized examples by topic and updated the tutorials, API reference,
  and custom-basis guide for the current implementation.

### Fixed

- Apply numerical coefficient cutoffs after contributions merge, using the same rule
  for existing terms and emitted terms.
- Reject unused local digits in Weyl operator keys and reference states before evaluation.
- Handle hybrid tensor labels that cross machine-word boundaries.
  Weyl MPS contraction supports local dimensions from 2 through 16.
- Corrected truncator descriptions. `TermBudget` sets an activation threshold rather
  than a minimum retained count. `FrequencyTruncator` limits scalar-factor grade,
  and `Simplify` rewrites scalar expressions without loss.

### Removed

- Removed the asv configuration and the `benchmarks` extra. The benchmark suite does not use them.
- Removed the previous propagation and term-storage implementations.
- Removed the experimental `SpinOne`, `FockDyad`, `LossPauli`, `LossMajorana`, and
  `LossDirac` classes and their modules from the development API.

## [0.1.9] - Not published

This version records development before the partition-engine replacement.
It was not published.

### Added

- Added `Basis`, `Expansion`, and `BitMask` for operator algebras defined in Python.
  Basis methods compile through xDSL and LLVM for use by the Rust runtime.
- Added `Propagator` and `SurrogatePropagator` for compiled operator bases.
  `Circuit`, `Rotation`, and `Parameter` provide the common circuit interface.
- Added Python-defined Pauli, Majorana, and Dirac bases through the compiled basis interface.
- Added `CompiledNoise`, `CompiledTruncator`, and typed policy inputs in `propaq.policies`.
  Policies support bound parameters, scalar tables, unsigned words, explicit counters,
  and table or term evaluation scopes.
- Added `DepolarizingNoise` for Pauli operators and `BasisNoise` for basis-defined actions.
- Added an optional Clifford frame for compatible Hermitian binary algebras.
- Added `EnginePhasesEvent` and closing run records with engine phase timings.
- Added a simulation gallery to the README.

### Changed

- Named Pauli and Majorana propagators delegate to the compiled runtime.
  The generic propagators accept user-defined bases without a Rust toolchain.
- Surrogate propagation uses general scalar expression tapes for expansion-valued
  actions, complex coefficients, and phased generators. Models provide real and
  complex evaluation methods and support saved model files.
- Framework adapters produce public circuit objects and preserve symbolic angle
  factors, offsets, and supported generator phases.
- Term files store compiled algebra identities and support complex coefficients.
  Hybrid MPS contraction accepts custom bases with local matrix representations.
- Python 3.11 or later and maturin 1.12.1 or later are required.
  The compiler uses xDSL and llvmlite.

### Removed

- Removed `NativeNoiseModel`, `NativeTruncator`, `propaq.noise.native`, and the shared
  library plugin ABI. Use `CompiledNoise` and `CompiledTruncator` instead.
  Removed the C, Rust, and Julia plugin examples and their guide. There are no shims.
- Removed `propaq.propagators.pauli`, `propaq.propagators.majorana`,
  `propaq.propagators.surrogate_pauli`, and `propaq.propagators.surrogate_majorana`.
  Import named propagators from `propaq` or `propaq.propagators`, or use the generic classes.
- Removed `propaq.datatypes.pauli.pauli` and `propaq.datatypes.majorana.majorana`.
  There are no shims.
- Removed `propaq.circuits.pauli.rotation` and `propaq.circuits.majorana.rotation`.
  Use `propaq.circuits.pauli.rotations` and `propaq.circuits.majorana.rotations`.
- Removed obsolete benchmark suites and development-only tests.

## [0.1.8] - 2026-10-02

### Added

- Added `NOTICE` and source notices for code translated or modified from monoprop.
  The README identifies the adopted components and their upstream project.

### Changed

- Removed the duplicate MIT license text from the README.
  The repository license file and Apache 2.0 badge provide the license information.

### Fixed

- Fixed the documentation build by selecting the generic x86-64 target and replacing
  the Rust build cache key.
- Corrected Rust documentation formatting and URL markup.

## [0.1.7] - 2026-09-21

### Fixed

- Updated the Python package license classifier and README badge to Apache 2.0,
  matching the license file shipped in 0.1.6.

## [0.1.6] - 2026-09-18

### Changed

- Replaced the MIT license file with the Apache License 2.0 text.

## [0.1.5] - 2026-09-08

### Added

- Added `AbstractTerm`, `AbstractTermSum`, and `DictTermSum` for bases defined in Python.
  The interfaces include system sizes, diagonal overlaps, adjoints, packed words,
  and term-file operations with real coefficients.
- Added `AbstractRotation` and `AbstractCircuit` in `propaq.circuits`.
  `PauliRotation` and `MajoranaRotation` implement the rotation interface.
- Added `resolve_truncation` and `ResolvedTruncation` in `propaq.truncation`
  for applying truncator settings in Python.
- Added a Python constructor for `PropagationResult`.
- Added the Propaq paper reference and citation details to the README.

### Changed

- `AbstractPropagator` implements the propagation workflow for Python-defined terms and circuits.
- Moved `TruncationPolicy` and `FrequencyTruncationPolicy` from `propaq.noise`
  to `propaq.truncation`. Update imports to use the truncation module.
- Renamed term diagonal-state methods to `trace_with_diag_state` and their state
  argument to `diag_state`. The abstract interface uses the `DiagState` type alias.
- Updated the custom qudit Weyl notebook to use the abstract interfaces.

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
- Added term-aware truncation and noise rules through the native plugin ABI.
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
