#!/bin/bash
#SBATCH --job-name=generic-candidate-profile
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=benchmarks/generic_scaling/results/round3-profile-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
unset PROPAQ_WORKER_STATS PROPAQ_ENGINE_DEBUG
base=benchmarks/generic_scaling
for variant in control stream stream-copy; do
    telemetry="$base/round3-$variant-telemetry.so"
    if [[ "$variant" == control ]]; then telemetry="$base/cpu-telemetry.so"; fi
    python -u -m benchmarks.generic_scaling.cpu_profile \
        --native "$base/round3-$variant.so" --telemetry "$telemetry" \
        --output "$base/results/round3-hardware-$variant-$SLURM_JOB_ID.jsonl" \
        --artifacts "$base/cpu-artifacts/$SLURM_JOB_ID/$variant" \
        --categories core cache stalls software --no-memory \
        --seconds 1 --min-gates 17 --repeats 2
done
date -u > "$base/results/round3-profile-$SLURM_JOB_ID.complete.log"
