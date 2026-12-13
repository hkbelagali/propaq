#!/bin/bash
#SBATCH --job-name=dirac-summary
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=benchmarks/dirac_paper/trajectory-summary-%j.log
set -eo pipefail
cd "${PROPAQ_REPO_ROOT:-$SLURM_SUBMIT_DIR}"
python -m benchmarks.dirac_paper.status \
    benchmarks/dirac_paper/full-u8-eps1e-3 \
    benchmarks/dirac_paper/full-u1-eps1e-3 \
    --output benchmarks/dirac_paper/FULL_TRAJECTORY_STATUS.md
