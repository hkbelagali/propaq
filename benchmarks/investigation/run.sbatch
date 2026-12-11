#!/bin/bash
#SBATCH --job-name=propaq-isolate
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amd20
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --sockets-per-node=4
#SBATCH --cores-per-socket=16
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -e
source /mnt/gs21/scratch/belagal1/r2dev/env.sh
TASK_ROOT=/mnt/home/belagal1/propaq-benchmark-suite/propaq/benchmarks/investigation
export PYTHONPATH=/mnt/gs21/scratch/belagal1/trotter_rerun/site
export PROPAQ_CACHE_DIR=$TASK_ROOT/cache
export PROPAQ_BUILD_MEMORY_MIB=8000 CARGO_NET_OFFLINE=true
export RAYON_NUM_THREADS=64 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u "$TASK_ROOT/isolate.py" --out "$TASK_ROOT/results-$SLURM_JOB_ID" --threads 64
