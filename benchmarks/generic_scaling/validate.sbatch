#!/bin/bash
#SBATCH --job-name=generic-validation
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --threads-per-core=1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=benchmarks/generic_scaling/results/validation-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=8
python -u -m benchmarks.generic_scaling.validate \
    --native benchmarks/generic_scaling/production-target/release/lib_rust_core.so -q
