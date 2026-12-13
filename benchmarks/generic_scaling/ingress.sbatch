#!/bin/bash
#SBATCH --job-name=generic-ingress
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=benchmarks/generic_scaling/results/ingress-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
base=benchmarks/generic_scaling
python -u -m benchmarks.generic_scaling.ingress \
    --native "$base/production-before-ingress.so" \
    --output "$base/results/ingress-before-$SLURM_JOB_ID.jsonl"
python -u -m benchmarks.generic_scaling.ingress \
    --native "$base/production-target/release/lib_rust_core.so" \
    --output "$base/results/ingress-after-$SLURM_JOB_ID.jsonl"
python -u -m benchmarks.generic_scaling.ingress \
    --native "$base/production-target/release/lib_rust_core.so" \
    --counts 1048576 --output "$base/results/ingress-million-$SLURM_JOB_ID.jsonl"
