# Calibration verification

The release extension was built offline with CPython 3.12 and
`RUSTFLAGS='-C target-cpu=znver2'`. It was installed with atomic replacement.
The measured frozen source and local source use the same extension hash.
Native type stubs were regenerated with the workspace `stub_gen` binary.

- The full Python suite passed with 1395 tests passed, 32 skipped and 42 warnings.
- The final focused replay and reporting suite passed all 22 tests. This includes
  the eight report tests added after the full suite was collected.
- The Rust workspace tests and doctests passed with 308 tests.
- Strict Clippy passed for all workspace targets.
- Rustdoc passed with warnings and missing documentation denied.
- Mypy passed for the three calibration modules and two focused test modules.
- Ruff checks and formatting passed for those five files.
- Cargo formatting, Slurm shell syntax and `git diff --check` passed.

The replay tests compare every final coefficient for all four physical bases
at 64-bit and 256-bit widths. They compare the automatic real path, the general
real path, arena replay and fixed replay. Relative and absolute tolerances are
$10^{-12}$. Tests also require equal physical work on both Pauli and Majorana
dispatch modes and the Dirac and Weyl paths.

The table constructor rejects source domains that are not closed, destination
changes outside the active bits, duplicate destinations, unordered rows and
selector collisions. Native capture tests include missing executable owners,
wrong input widths, empty inputs and nonfinite angles. Report tests reject
different hardware, action identities, expectations, branch counts, sample
counts, missing cases and duplicate cases.

The large AMR run validates each captured row for all four gate inputs through
both replay interfaces before timing. It checks term counts and expectations
after every timed call. Expectations use relative tolerance $10^{-10}$ and
absolute tolerance $10^{-9}$. Logged physical work must match exactly.
The table digest includes gate inputs, ordered destination deltas and exact
floating-point factor encodings.

The architecture review retained the runtime descriptor constructor and JIT
factory. Replay data use a frozen record with a named capture constructor.
The descriptor retains both compiled owners. The new capture method borrows
the descriptor for the complete call, including while the GIL is released.
No new unsafe block, runtime ABI field, production backend or dependency was
needed. The existing row selection, store, routing and readout implementations
remain in use.

The initial tests found a test-only call to the native `words` property and a
fixture type inference issue. Both were corrected before final verification.
The full suite and focused final suite passed without weakened assertions.

Job `22781779` completed on `amr-192` with 64 allocated CPUs in 2 minutes and
11 seconds. Its peak batch memory was 679608 KiB. All source and diagnostic
records are retained. Large shared-node wall-time variation limits precise
speedup attribution. The controls are finite-domain calibrations and do not
implement arbitrary angles, new generators, growth, pruning or symbolic actions.
