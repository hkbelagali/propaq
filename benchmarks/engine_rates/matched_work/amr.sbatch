#!/bin/bash
#SBATCH --job-name=matched-engine
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=benchmarks/engine_rates/matched_work/amr-%j.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${ENGINE_MATCHED_SOURCE:?set the frozen matched source directory}"
export PYTHONPATH="$ENGINE_MATCHED_SOURCE"
lscpu | rg 'Model name'
lscpu | rg -q 'AMD EPYC 7H12'
cd "$ENGINE_MATCHED_SOURCE"
python -u -m benchmarks.engine_rates.matched --require-amr \
    --output "$PROPAQ_REPO_ROOT/benchmarks/engine_rates/matched_work/process-a-$SLURM_JOB_ID.jsonl"
python -u -m benchmarks.engine_rates.matched --require-amr --reverse \
    --output "$PROPAQ_REPO_ROOT/benchmarks/engine_rates/matched_work/process-b-$SLURM_JOB_ID.jsonl"
