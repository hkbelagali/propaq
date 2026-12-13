#!/bin/bash
#SBATCH --job-name=generic-candidates
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=benchmarks/generic_scaling/results/round3-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
unset PROPAQ_WORKER_STATS PROPAQ_ENGINE_DEBUG
base=benchmarks/generic_scaling
case "${1:-dispatch}" in
    dispatch) variants=(control stream dispatch both both dispatch stream control) ;;
    copy) variants=(control stream copy stream-copy stream-copy copy stream control) ;;
    *) exit 2 ;;
esac
for gates in 129 16; do
    block=0
    for variant in "${variants[@]}"; do
        extra=()
        if [[ "$block" == 0 ]]; then extra+=(--write-references); fi
        python -u -m benchmarks.generic_scaling.run --require-amr \
            --native "$base/round3-$variant.so" \
            --output "$base/results/round3-$gates-$block-$variant-$SLURM_JOB_ID.jsonl" \
            --inputs-from "$base/references" \
            --references "$base/references-round3-$SLURM_JOB_ID-$gates" \
            --counts 262144 --workers 64 --gates "$gates" --repeats 3 "${extra[@]}"
        block=$((block + 1))
    done
done
date -u > "$base/results/round3-$SLURM_JOB_ID.complete"
