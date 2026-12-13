#!/bin/bash
#SBATCH --job-name=dirac-paper
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=benchmarks/dirac_paper/amr-%j.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${ENGINE_PAPER_SOURCE:?set the frozen paper source directory}"
export PYTHONPATH="$ENGINE_PAPER_SOURCE"
lscpu | rg 'Model name'
lscpu | rg -q 'AMD EPYC 7H12'
cd "$ENGINE_PAPER_SOURCE"
python -u -m benchmarks.dirac_paper.run --require-amr \
    --output "$PROPAQ_REPO_ROOT/benchmarks/dirac_paper/curves-$SLURM_JOB_ID.jsonl"
