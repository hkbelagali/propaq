#!/bin/bash
#SBATCH --job-name=xdsl-gap
#SBATCH --account=general
#SBATCH --partition=general-short
#SBATCH --constraint=amd20
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --sockets-per-node=4
#SBATCH --cores-per-socket=16
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=450G
#SBATCH --time=01:00:00
#SBATCH --output=xdsl-gap-%j.log
set -euo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
GAP_ROOT="$PROPAQ_REPO_ROOT/benchmarks/xdsl_gap"
BENCH_SRC="${PROPAQ_BENCHMARK_SRC:-$PROPAQ_REPO_ROOT/../bench/propaq-benchmarks/src}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=64
hostname
lscpu | rg 'Model name|Socket|Core\(s\)'
rg Cpus_allowed_list /proc/self/status
cd "$GAP_ROOT"
export PYTHONPATH="$BENCH_SRC"
python -u -P profile_gap.py "baseline-$SLURM_JOB_ID" 64 > "baseline-$SLURM_JOB_ID.log" 2>&1
export PYTHONPATH="$GAP_ROOT/candidate:$BENCH_SRC"
export PROPAQ_SOURCE_DIR="${PROPAQ_SOURCE_DIR:-$GAP_ROOT/candsrc}"
export PROPAQ_CACHE_DIR="$GAP_ROOT/cache-candidate-amd20" PROPAQ_BUILD_JOBS=8 PROPAQ_BUILD_MEMORY_MIB=16000 CARGO_NET_OFFLINE=true
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
python -u -P profile_gap.py "candidate-$SLURM_JOB_ID" 64 > "candidate-$SLURM_JOB_ID.log" 2>&1
for attempt in $(seq 1 120); do
    if test -f "$GAP_ROOT/ready"; then break; fi
    sleep 10
done
test -f "$GAP_ROOT/ready"
export PYTHONPATH="$GAP_ROOT/stage:$BENCH_SRC" PROPAQ_ENGINE_DEBUG=1
python -u -P profile_gap.py "updated-$SLURM_JOB_ID" 64 > "updated-$SLURM_JOB_ID.log" 2>&1
