#!/bin/bash
#SBATCH --job-name=policy-overhead
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=benchmarks/engine_rates/policy-overhead-%j.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
: "${ENGINE_POLICY_SOURCE:?set the frozen policy source directory}"
export PYTHONPATH="$ENGINE_POLICY_SOURCE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ENGINE_POLICY_SOURCE"
exec python -u -m benchmarks.engine_rates.policy_overhead --require-amr \
    --output "$PROPAQ_REPO_ROOT/benchmarks/engine_rates/policy-overhead-$SLURM_JOB_ID.json"
