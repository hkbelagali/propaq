#!/bin/bash
#SBATCH --job-name=generic-scaling
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --sockets-per-node=4
#SBATCH --cores-per-socket=16
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=benchmarks/generic_scaling/results/pilot-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the prepared environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=benchmarks/generic_scaling
python -u -m benchmarks.generic_scaling.run --require-amr --native "$base/baseline-u8.so" \
    --output "$base/results/baseline-$SLURM_JOB_ID.jsonl" \
    --references "$base/references" --write-references --public-check "$@"
python -u -m benchmarks.generic_scaling.run --require-amr --native "$base/lean-u8.so" \
    --output "$base/results/candidate-$SLURM_JOB_ID.jsonl" \
    --references "$base/references" "$@"
