# Physics reproduction verification

The final focused suite passed all 38 tests. It includes the paper validation,
existing engine rate checks, independent packed-product checks and the existing
interacting Hubbard example. These checks run with the existing CPython 3.12
benchmark environment and the unchanged release native extension.

New tests cover the integer spectrum and exact free revival of the 6 x 6
Hamiltonian, unitarity and second-order convergence of the independent Trotter
reference, Dirac density factorization, exact per-species cutoff dynamics for
both interaction strengths and a growing Weyl observable. Report tests reject
nonfinite values and disagreement with the numerical reference.

The full AMR curves independently check every sampled result. Free single-site
densities agree with the dense single-particle Trotter reference within
$10^{-9}$ and preserve the total particle number within $10^{-8}$. The measured
maximum doublon error is below $4\times10^{-14}$. Interacting and Weyl checks
use tolerance $2\times10^{-9}$ against dense fixed-sector and full-Hilbert-space
Trotter references respectively. Their measured errors are also below
$4\times10^{-14}$.

Mypy passed for the model, runner, report, shared reference helper and physics
tests. The plotting module passed separately with the base interpreter that has
Matplotlib installed. Ruff lint and formatting checks passed for the changed
Python sources. Slurm shell syntax and `git diff --check` passed.

The simulation environment has no Matplotlib. Figures were exported with the
available base Matplotlib 3.11.0 environment without installing dependencies.
The PNG was visually inspected. A PDF and CSV are also retained.

The architecture review retained the existing `Basis` extension contract and
`Propagator` construction. The exact species cutoff is a benchmark-only Dirac
subclass with an ordinary compiled `keep` method. Circuit and reference builders
are functions rather than a new constructor hierarchy. The existing independent
occupation-bitstring reference is reused. Its numeric angle requirement is now
checked explicitly. The dense tensor helper was extracted from tests into a
shared benchmark module so the new runner does not depend on pytest.

No production engine or Rust code was changed for these experiments. The native
hash and frozen source hashes are retained in the raw data. This benchmark does
not use the finite-domain replay controls from the preceding calibration.

Job `22782221` completed on `amr-192` with 64 allocated CPUs in 110 seconds.
The physical core count is checked from Linux topology, not inferred from thread
count. Peak batch memory was 421024 KiB. Timings are one trajectory per case,
not medians or statistical speedup estimates. The shared node and small retained
expansions limit performance extrapolation.

The full test suite was not repeated for this benchmark-only change. The focused
checks include every consumer of the extracted dense helper and the modified
numeric reference example. The prior full native suite result remains documented
with the matched-work calibration.
