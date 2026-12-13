#!/bin/bash
#SBATCH --job-name=engine-gap
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=benchmarks/engine_rates/fast_path_gap/interleave-%j.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${ENGINE_BASELINE_SOURCE:?set the frozen baseline source}"
: "${ENGINE_FINAL_SOURCE:?set the frozen final source}"
: "${ENGINE_PACKED_SOURCE:?set the frozen packed source}"
lscpu | rg 'Model name'
lscpu | rg -q 'AMD EPYC 7H12'
for label in baseline-a packed-a final-a final-b packed-b baseline-b; do
    if [[ "$label" == baseline-* ]]; then
        source_root="$ENGINE_BASELINE_SOURCE"
    elif [[ "$label" == packed-* ]]; then
        source_root="$ENGINE_PACKED_SOURCE"
    else
        source_root="$ENGINE_FINAL_SOURCE"
    fi
    export PYTHONPATH="$source_root"
    cd "$source_root"
    python -u -m benchmarks.engine_rates.run --require-amr \
        --output "$PROPAQ_REPO_ROOT/benchmarks/engine_rates/fast_path_gap/$label-$SLURM_JOB_ID.jsonl" \
        --bits 128 --counts 32768 --workers 64 --repeats 7 --gates 8
done
