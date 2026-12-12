# xDSL performance gap scripts

These Slurm scripts retain the 64 CPU, AMD EPYC, affinity, and memory settings
used for the performance runs. They do not select a Rust toolchain or Python
environment for you.

Run `sbatch` from the propaq repository root so the relative Slurm output files
land in that directory. Set `PROPAQ_REPO_ROOT` if the working directory is not
the repository root. The scripts use these defaults:

- `PROPAQ_BENCHMARK_SRC` points to `../bench/propaq-benchmarks/src`.
- `PROPAQ_BENCHMARK_ROOT` points to `../bench/propaq-benchmarks` for
  `profile_gap.py`.
- `PROPAQ_VENV_ACTIVATE` points to `.venv/bin/activate` under the repository.
- `PROPAQ_SOURCE_DIR` points to `benchmarks/xdsl_gap/candsrc`.
- `PROPAQ_ENV_SCRIPT` is optional and can point to a shell script that prepares
  the environment before the virtual environment is activated.

Override any path that differs on the cluster. Confirm that the benchmark source
tree, virtual environment, and Rust source directory exist before submitting a
job. The scripts write job output and profile data under the submission
directory and this benchmark directory, respectively.
