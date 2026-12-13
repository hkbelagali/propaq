# Generic numeric expansion lowering

The retained compiler keeps bounded numeric expansion groups as LLVM values.
It materializes these values at dynamic arena boundaries with one buffer callback.
Selection uses IR properties and available numeric kernels. No basis name or basis kind selects this optimization.

## Confirmed performance

Job `22843745` ran on `amr-197` with 64 physical AMD EPYC 7H12 cores.
Each input has 262144 resident terms, 128 bit keys, and complex128 coefficients.
Each circuit has 129 gates and retains a closed key set.
There is no noise, coefficient cutoff, or Clifford deferral.

Both strategies use the same frozen Rust engine and runtime ABI.
Only the LLVM expansion representation changes.
The order is arena, numeric, numeric, arena.
Each block has one warm run and three timed samples.
The table pools six samples per strategy.
Every complete output vector matches exactly.

| Basis on the general path | Arena seconds | Numeric seconds | Speedup |
| --- | --- | --- | --- |
| Dirac | 2.695515 | 1.927394 | 1.399x |
| Weyl | 4.588008 | 3.519898 | 1.303x |

Times include native initialization, propagation, readout, and teardown.
They exclude Python input conversion, compilation, pool construction, and output validation.
The [summary](results/round4-final-summary.json) retains every sample and range.

Separate gate-window measurements exclude the first gate, initialization, and readout.
Each hardware group has one observation per strategy and basis in this confirmation.
All 16 hardware passes have 100 percent scheduling coverage.

| Basis | Arena instructions per resident term-gate | Numeric instructions | Arena IPC | Numeric IPC |
| --- | --- | --- | --- | --- |
| Dirac | 31191.6 | 22708.7 | 2.184 | 2.239 |
| Weyl | 59716.3 | 54189.3 | 2.755 | 2.819 |

Instructions decrease by approximately 27.2 percent for Dirac and 9.3 percent for Weyl.
Gate-window and complete-run timings use separate observations and scopes.
Their ratios need not agree.
Instruction counts include all measured workers and use a build with frame pointers.
They can differ from ordinary release builds.

| Basis | Arena API calls per resident term-gate | Numeric API calls | Rust allocations per resident term-gate in both strategies |
| --- | --- | --- | --- |
| Dirac | 89.134 | 29.253 | 0.500496 |
| Weyl | 75.070 | 31.189 | 0.562996 |

The API call reductions are approximately 67.2 and 58.5 percent.
Generated product and adjoint callbacks are counted separately.
Their call counts remain unchanged in the measured cases.
Allocation frequency remains unchanged.
Generic cache misses per resident term-gate change from 5.187 to 5.161 for Dirac and from 6.327 to 6.228 for Weyl.
These events do not measure DRAM traffic alone.
The results support less intermediate processing and dispatch rather than an allocation-rate improvement.

## Strategy selection

Forcing the new pass onto an already direct numeric kernel gives no reliable benefit.
The same confirmation records Pauli at 95.042 versus 96.161 ms and Majorana at 102.470 versus 113.414 ms.
These forced-pass results are not claimed as improvements.

The retained automatic strategy first checks for a successfully compiled direct numeric action.
When one exists, its numeric helper lowering remains the arena-control version.
Otherwise, bounded numeric groups use the new representation.
An explicit limit on the private lowerer remains a diagnostic override for comparisons.

The [strategy verification](results/round4-auto-selection-verified.json) compares complete optimized LLVM modules.
Automatic selection produces byte-identical arena-control LLVM for Pauli and Majorana.
It produces byte-identical measured numeric LLVM for Dirac and Weyl.
This confirms code selection rather than providing another timing observation.
A synthetic subclass test checks the same selection rule independently of builtin class names.

## Representation and correctness

Each numeric value has ordered term slots with key words and complex128 factors.
An exact zero factor marks an inactive slot.
Active keys are distinct.
The compiler preserves first-key encounter order and the original order of additions for each key.
It merges duplicates before a later scaling operation.
It does not distribute multiplication across an addition.

Scaling preserves key uniqueness, so it needs no duplicate-key scan.
Adding two compact inputs compares only cross-input key pairs.
Products still compact their combined results.
Zero inputs guard basis calls before execution, including calls that can fail.
Numeric multiplication retains the runtime's exact-zero, unit, real, and complex cases.

The default limit is eight slots, subject to a budget of 64 key words.
The limit selects a representation. Larger groups retain their complete arena representation.
Symbolic values and expansion values carried through dynamic regions also retain that representation.
Unbounded products continue through the existing callbacks.
Leaf helpers use LLVM value returns only when their IR proves a suitable bound.
Unused value helpers are not emitted.

Entry-block scratch buffers prevent repeated stack allocation inside row loops.
The buffer callback copies keys and factors before returning.
It preserves compaction order and rejects null nonempty buffers and invalid lengths.
The numeric helper keeps a weak reference to its owning emitter.
Existing module, descriptor, and arena constructors remain sufficient.
No new public construction interface or basis definition is required.

## Runtime integration

The internal runtime ABI is now `2.22` with 22 arena callbacks.
The appended callback is `expansion_from_buffer`.
Compiler metadata, the Python runtime query, native adapter checks, and optional callback counters agree on this layout.
Program fingerprints include the ABI and numeric representation limit.
The benchmark adapter rejects incompatible compiler and runtime versions before execution.

The local Python 3.12 extension was rebuilt and replaced atomically after validation.
The prior library remains as a rollback artifact.
The [installation record](results/round4-runtime-install.json) contains both hashes.
Existing Python processes need a restart to use the rebuilt extension.
Other Python environments must rebuild their matching extension.
Earlier ABI `2.21` benchmark binaries require their matching historical compiler and adapter.

## Validation

The numeric algorithms pass 1470 Python tests with 32 skips.
After automatic strategy selection, the compiler suite passes 499 tests with 7 skips.
The installed runtime passes the numerical expansion and phased Dirac checks.
Tests cover intermediate rounding, runtime key aliases, zero inputs, dynamic loops, and keys up to 64 words.
Core tests cover buffer ownership, exact-zero compaction, null inputs, and length overflow.
The core passes 176 tests normally and 177 with profiling.
Strict Clippy, Rust formatting, core documentation, Ruff, and mypy checks pass.

The first prototype campaign is exploratory only.
An `objcopy` diagnostic rewrote an ELF file while extracting its code section and changed its file hash.
The summary validator rejected the mixed binary hashes.
Its timings are excluded from confirmed speedup claims.
The confirmation uses separate untouched frozen files.

The ownership review preserves byte-identical LLVM for all four original prototype programs.
The retained algorithms then remove redundant scans and unused helpers.
Those changes are included in the confirmed comparison.
No basis implementation changes in this campaign.
Formal STE validation was unavailable. Authored prose and local links were checked against the project restrictions.

## Reproduction

Use the supported ICER Python and Rust environments from the [scaling guide](README.md).
Build a matching extension without changing the workspace release profile.

```sh
build_dir=$(mktemp -d)
RUSTFLAGS='-C target-cpu=znver2' CARGO_PROFILE_RELEASE_DEBUG=0 \
    CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 \
    cargo build --release --offline --lib -p propaq --features extension-module \
    --target-dir "$build_dir"
cp "$build_dir/release/lib_rust_core.so" benchmarks/generic_scaling/round4-python-final.so
export RUSTFLAGS='-C target-cpu=znver2 -C force-frame-pointers=yes'
export CARGO_PROFILE_RELEASE_DEBUG=1 CARGO_BUILD_JOBS=4
cargo build --release --offline --manifest-path benchmarks/generic_scaling/native/Cargo.toml
cp benchmarks/generic_scaling/native/target/release/lib_engine_scaling.so benchmarks/generic_scaling/round4-native-final.so
cargo build --release --offline --features telemetry --manifest-path benchmarks/generic_scaling/native/Cargo.toml
cp benchmarks/generic_scaling/native/target/release/lib_engine_scaling.so benchmarks/generic_scaling/round4-telemetry-final.so
sbatch --export=ALL benchmarks/generic_scaling/round4.sbatch confirm
```

Export the ICER environment script variables described in the scaling guide before submission.
Do not overwrite frozen libraries during a running comparison.
The full script mode also measures 16 gate circuits.
The published confirmation used only 129 gates.

```sh
python -m benchmarks.generic_scaling.summarize_numeric \
    --jobs 22843745 \
    --output benchmarks/generic_scaling/results/round4-final-summary.json
```

The confirmed workloads use one term count, key width, coefficient type, and circuit family.
Tests cover additional contracts but do not establish their performance.
No result establishes optimal engine performance.
