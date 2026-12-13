# Follow-up verification

The final source uses the release native extension built for `znver2` and the
shared CPython 3.12 environment. The final Python suite passed with 1381 tests
passed, 32 skipped and 42 warnings. The full Rust workspace tests and doctests
passed with 308 tests. Strict Clippy passed for all workspace targets.
Cargo formatting and strict Rustdoc also passed.

After the Weyl formula ablation, the selected source restored site-based
multiplication and retained packed commutation and weight. All 37 focused
engine, algebra and numeric shortcut tests passed again. The notebook arithmetic
checks and scoped Python tooling were also repeated after that selection.

Ruff lint and format checks passed for the changed Python implementation and
test files. Mypy passed for the six implementation and arithmetic test files,
and separately for ten benchmark and focused test modules. The latter command
uses `--explicit-package-bases` and explicit file inputs. Recursive checking
of the ignored source snapshots is inappropriate because they contain duplicate
package names. Initial broad invocations reported those duplicate modules.
The explicit-file check passed without suppressions.

Independent dense tests cover exhaustive small Dirac and Weyl products and
random multisite products. Wide scalar reference tests cover 17, 33 and 65
sites. They include Weyl commutation and weight. The original site-based Dirac
product remains a test fixture for nested compiler loop scope and independent
arithmetic checks. Its loop assertions are retained.

The notebook definition cell passed 4675 dense product and commutation checks
for dimensions 2 through 7, plus weight checks. The complete plotting notebook
was not executed. The local environment has no Matplotlib package.

Additional tests cover empty batches with invalid angle handles, CPU-specific
bit permutation selection, signed unit-phase exponents and fixed strides across
word boundaries. The phase tests include the signed 64-bit minimum.

The paired report checks hardware affinity, physical cores, logical work,
term counts and expectation values before reporting rates. Aggregation retains
all samples and checks binary hashes and replicate work. Phase diagnostics run
separately from timing samples. Slurm shell syntax and `git diff --check` passed.

The architecture review retained the descriptor factory, runtime constructor,
callback ownership and arena handle lifetime. Private memo entries own keys
and expansions and expire at the next batch. No cross-program pointer cache,
new public construction hierarchy or dependency was introduced.
