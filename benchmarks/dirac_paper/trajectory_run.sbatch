#!/bin/bash
#SBATCH --job-name=dirac-run
#SBATCH --account=general
#SBATCH --partition=general-long
#SBATCH --constraint=amr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@90
#SBATCH --array=0-1%1
#SBATCH --output=benchmarks/dirac_paper/run-%A-%a.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${ENGINE_TRAJECTORY_SOURCE:?set the frozen trajectory source directory}"
: "${TRAJECTORY_RESUME_RUNNER_SHA256:?set the reviewed checkpoint runner hash}"
export PYTHONPATH="$ENGINE_TRAJECTORY_SOURCE"
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then interaction=8; else interaction=1; fi
lscpu | rg 'Model name'
lscpu | rg -q 'AMD EPYC 7H12'
cd "$ENGINE_TRAJECTORY_SOURCE"
exec python -u -m benchmarks.dirac_paper.trajectory --require-amr --resume \
    --interaction "$interaction" \
    --output "$PROPAQ_REPO_ROOT/benchmarks/dirac_paper/full-u$interaction-eps1e-3" \
    --max-seconds 85500 --max-rss-gib 48 --no-operator-checkpoints \
    --resume-runner-sha256 "$TRAJECTORY_RESUME_RUNNER_SHA256"
