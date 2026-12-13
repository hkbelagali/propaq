#!/bin/bash
#SBATCH --job-name=engine-factors
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=benchmarks/engine_rates/fast_path_gap/factorial-%j.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${ENGINE_SNAPSHOT_ROOT:?set the frozen source directory}"
lscpu | rg 'Model name'
lscpu | rg -q 'AMD EPYC 7H12'
for label in baseline-a native-only-a python-only-a final-a final-b python-only-b native-only-b baseline-b; do
    variant="${label%-?}"
    source_root="$ENGINE_SNAPSHOT_ROOT/gap-$variant"
    export PYTHONPATH="$source_root"
    cd "$source_root"
    python -u -m benchmarks.engine_rates.run --require-amr \
        --output "$PROPAQ_REPO_ROOT/benchmarks/engine_rates/fast_path_gap/$label-$SLURM_JOB_ID.jsonl" \
        --bits 128 --counts 32768 --workers 64 --repeats 7 --gates 8
done
