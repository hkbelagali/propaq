#!/bin/bash
#SBATCH --job-name=propaq-generic-fix
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amd22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --time=00:08:00
set -e
source /mnt/gs21/scratch/belagal1/r2dev/env.sh
TASK_ROOT=/mnt/home/belagal1/propaq-benchmark-suite/propaq/benchmarks/investigation
TASK_OUT=$TASK_ROOT/results-generic-$SLURM_JOB_ID
mkdir -p "$TASK_OUT"
export PYTHONPATH=$TASK_ROOT/candidate:/mnt/gs21/scratch/belagal1/trotter_rerun/site
export PROPAQ_SOURCE_DIR=/mnt/home/belagal1/propaq-benchmark-suite/propaq
export PROPAQ_CACHE_DIR=$TASK_ROOT/cache-generic-portable
export PROPAQ_BUILD_MEMORY_MIB=8000 PROPAQ_BUILD_JOBS=4 CARGO_NET_OFFLINE=true
export RUSTFLAGS='-C target-cpu=znver2'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u "$TASK_ROOT/generic_compare.py" --variant candidate --compile-only --require-cache-hit --out "$TASK_OUT/cache-hit.json"
python -u "$TASK_ROOT/generic_compare.py" --variant original --steps 1 --out "$TASK_OUT/original-1.json"
python -u "$TASK_ROOT/generic_compare.py" --variant candidate --steps 1 --require-cache-hit --out "$TASK_OUT/candidate-1.json"
python -u "$TASK_ROOT/generic_compare.py" --variant fast --steps 1 --out "$TASK_OUT/fast-1.json"
python -u "$TASK_ROOT/generic_compare.py" --variant candidate --steps 3 --require-cache-hit --out "$TASK_OUT/candidate-3.json"
python -u "$TASK_ROOT/generic_compare.py" --variant fast --steps 3 --out "$TASK_OUT/fast-3.json"
