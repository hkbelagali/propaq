#!/bin/bash
#SBATCH --job-name=generic-ablate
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
#SBATCH --output=benchmarks/generic_scaling/results/ablate-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=benchmarks/generic_scaling
for variant in baseline bulk inline lean; do
    test -f "$base/$variant-u8.so"
    extra=()
    if [[ "$variant" == baseline ]]; then extra+=(--write-references); fi
    python -u -m benchmarks.generic_scaling.run --require-amr \
        --native "$base/$variant-u8.so" --output "$base/results/$variant-$SLURM_JOB_ID.jsonl" \
        --inputs-from "$base/references" --references "$base/references-u8-restarted" \
        --workers 64 --repeats 5 "${extra[@]}" "$@"
done
