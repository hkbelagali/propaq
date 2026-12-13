#!/bin/bash
#SBATCH --job-name=generic-profile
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
#SBATCH --time=00:15:00
#SBATCH --output=benchmarks/generic_scaling/results/profile-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=benchmarks/generic_scaling
lscpu > "$base/results/topology-$SLURM_JOB_ID.log"
if command -v perf >/dev/null; then
    perf stat -e cycles,instructions,cache-misses -- true \
        2> "$base/results/perf-access-$SLURM_JOB_ID.log" || true
fi
for basis in Pauli Majorana Dirac Weyl; do
    PROPAQ_WORKER_STATS=1 python -u -m benchmarks.generic_scaling.run --require-amr \
        --native "$base/round2-control.so" \
        --output "$base/results/profile-$basis-$SLURM_JOB_ID.jsonl" \
        --inputs-from "$base/references" --references "$base/references-u8-restarted" \
        --bases "$basis" --counts 262144 --workers 64 --repeats 1 \
        2> "$base/results/workers-$basis-$SLURM_JOB_ID.jsonl"
done
