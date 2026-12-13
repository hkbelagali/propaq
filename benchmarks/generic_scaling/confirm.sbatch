#!/bin/bash
#SBATCH --job-name=generic-confirm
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
#SBATCH --output=benchmarks/generic_scaling/results/confirm-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=benchmarks/generic_scaling
for label in baseline-a lean-a lean-b baseline-b; do
    variant="${label%-*}"
    python -u -m benchmarks.generic_scaling.run --require-amr \
        --native "$base/$variant-u8.so" --output "$base/results/$label-$SLURM_JOB_ID.jsonl" \
        --inputs-from "$base/references" --references "$base/references-u8-restarted" \
        --workers 8 64 --repeats 5
done
# Million-term controls use original observables, prepared once before timing.
python -u -m benchmarks.generic_scaling.prepare_inputs --output "$base/references-million-inputs"
for variant in baseline lean; do
    extra=()
    if [[ "$variant" == baseline ]]; then extra+=(--write-references); fi
    python -u -m benchmarks.generic_scaling.run --require-amr \
        --native "$base/$variant-u8.so" --output "$base/results/$variant-million-$SLURM_JOB_ID.jsonl" \
        --inputs-from "$base/references-million-inputs" --references "$base/references-million-output" \
        --bases Pauli Majorana --counts 1048576 --workers 64 --repeats 7 "${extra[@]}"
done
