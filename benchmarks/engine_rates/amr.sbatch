#!/bin/bash
#SBATCH --job-name=engine-rates
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --sockets-per-node=4
#SBATCH --cores-per-socket=16
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=benchmarks/engine_rates/amr-%j.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ENGINE_BENCHMARK_SOURCE="${ENGINE_BENCHMARK_SOURCE:-$PROPAQ_REPO_ROOT}"
export PYTHONPATH="$ENGINE_BENCHMARK_SOURCE"
cd "$ENGINE_BENCHMARK_SOURCE"
python -u -m benchmarks.engine_rates.run --require-amr --output "$PROPAQ_REPO_ROOT/benchmarks/engine_rates/baseline-$SLURM_JOB_ID.jsonl" "$@"
if [[ -n "${ENGINE_CANDIDATE_SOURCE:-}" ]]; then
    for attempt in {1..120}; do
        if [[ -f "$ENGINE_CANDIDATE_SOURCE/ready" ]]; then break; fi
        sleep 5
    done
    test -f "$ENGINE_CANDIDATE_SOURCE/ready"
    export PYTHONPATH="$ENGINE_CANDIDATE_SOURCE"
    cd "$ENGINE_CANDIDATE_SOURCE"
    python -u -m benchmarks.engine_rates.run --require-amr --output "$PROPAQ_REPO_ROOT/benchmarks/engine_rates/candidate-$SLURM_JOB_ID.jsonl" "$@"
fi
