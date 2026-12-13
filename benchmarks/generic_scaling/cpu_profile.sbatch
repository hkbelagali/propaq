#!/bin/bash
#SBATCH --job-name=generic-cpu-profile
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=benchmarks/generic_scaling/results/cpu-profile-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
unset PROPAQ_WORKER_STATS PROPAQ_ENGINE_DEBUG
base=benchmarks/generic_scaling
lscpu > "$base/results/cpu-topology-$SLURM_JOB_ID.log"
python -u -m benchmarks.generic_scaling.cpu_profile \
    --native "$base/cpu-profile.so" --telemetry "$base/cpu-telemetry.so" \
    --output "$base/results/cpu-hardware-$SLURM_JOB_ID.jsonl" \
    --artifacts "$base/cpu-artifacts/$SLURM_JOB_ID/production" \
    --seconds 2 --repeats 2
python -u -m benchmarks.generic_scaling.cpu_profile \
    --native "$base/cpu-profile.so" --telemetry "$base/cpu-telemetry.so" \
    --output "$base/results/cpu-general-$SLURM_JOB_ID.jsonl" \
    --artifacts "$base/cpu-artifacts/$SLURM_JOB_ID/general" \
    --general --bases Pauli Majorana --seconds 1 --repeats 1
