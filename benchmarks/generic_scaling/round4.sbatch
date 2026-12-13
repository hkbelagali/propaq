#!/bin/bash
#SBATCH --job-name=generic-numeric-lowering
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=benchmarks/generic_scaling/results/round4-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
unset PROPAQ_WORKER_STATS PROPAQ_ENGINE_DEBUG
base=benchmarks/generic_scaling
lengths=(129 16)
repeats=5
hardware_repeats=2
case "${1:-full}" in
    full) ;;
    confirm) lengths=(129); repeats=3; hardware_repeats=1 ;;
    *) exit 2 ;;
esac
for gates in "${lengths[@]}"; do
    block=0
    for limit in 0 8 8 0; do
        extra=()
        if [[ "$block" == 0 ]]; then extra+=(--write-references); fi
        python -u -m benchmarks.generic_scaling.numeric_lowering \
            --runtime "$base/round4-python-final.so" --native "$base/round4-native-final.so" \
            --limit "$limit" --gates "$gates" --repeats "$repeats" \
            --references "$base/references-round4-$SLURM_JOB_ID" \
            --output "$base/results/round4-$gates-$block-$limit-$SLURM_JOB_ID.jsonl" "${extra[@]}"
        block=$((block + 1))
    done
    for limit in 0 8; do
        python -u -m benchmarks.generic_scaling.numeric_lowering \
            --runtime "$base/round4-python-final.so" --native "$base/round4-telemetry-final.so" \
            --limit "$limit" --gates "$gates" --repeats 3 --telemetry \
            --references "$base/references-round4-$SLURM_JOB_ID" \
            --output "$base/results/round4-counts-$gates-$limit-$SLURM_JOB_ID.jsonl"
    done
done
for limit in 0 8; do
    python -u -m benchmarks.generic_scaling.numeric_lowering \
        --runtime "$base/round4-python-final.so" --native "$base/round4-native-final.so" \
        --limit "$limit" --gates 129 --repeats "$hardware_repeats" --hardware \
        --references "$base/references-round4-$SLURM_JOB_ID" \
        --output "$base/results/round4-hardware-$limit-$SLURM_JOB_ID.jsonl"
done
date -u > "$base/results/round4-$SLURM_JOB_ID.complete.log"
