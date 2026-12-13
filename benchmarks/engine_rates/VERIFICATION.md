# Verification

The checks use the shared CPython 3.12 environment and the release extension
built with `RUSTFLAGS='-C target-cpu=znver2'`. Native extension replacement is
atomic so that a process can retain a previously loaded binary.

- The full Python suite passed with 1349 tests passed and 32 skipped. It reported
  42 warnings. This run used the final buffer reuse implementation.
- The final release passed all 12 focused engine rate and report tests. These include
  direct Python and native agreement, independent dense rotations for all four
  real bases, invalid diagnostic inputs and the Dirac branch regression.
- The Rust workspace tests and doctests passed with 307 tests. They were repeated
  after the final allocation change.
- Strict Clippy passed for the core and Python crates with all targets.
- Rustdoc passed with warnings and missing documentation denied.
- Mypy passed for the four benchmark Python modules and two test modules.
- Ruff checks and formatting passed for the new Python sources.
- Cargo formatting, the Slurm shell syntax check and `git diff --check` passed.

The dense checks cover all four generator keys used by each real-basis workload.
They use matrix exponentials with absolute and relative tolerances of
$2 \times 10^{-12}$. The paired report requires identical logical update counts
and gate term counts. It checks expectations with relative tolerance $10^{-9}$
and absolute tolerance $10^{-8}$. Small spectator cases also compare directly
against Python propagation. No local development-node timing is used as AMR
performance evidence.

The local environment has no Matplotlib package. The report uses tables and raw
JSON records. No plotting package was installed.
