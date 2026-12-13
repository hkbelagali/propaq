#!/bin/bash
#SBATCH --job-name=adaptive-frames
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=examples/papers/adaptive_frames/results/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${PROPAQ_ENV:?Set PROPAQ_ENV to the Python and Rust environment script}"
source "${PROPAQ_VENV:?Set PROPAQ_VENV to the prepared environment}/bin/activate"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1

python -m pytest examples/papers/adaptive_frames/tests.py -q
python -m examples.papers.adaptive_frames
python -m examples.papers.adaptive_frames.replicate --strength 1 --time 1.5 \
    --output examples/papers/adaptive_frames/results/lambda1-t1.5.json
python -m examples.papers.adaptive_frames.replicate --strength 0.25 --time 3 \
    --output examples/papers/adaptive_frames/results/lambda0.25-t3.json
