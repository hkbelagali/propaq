#!/bin/bash
#SBATCH --job-name=xdsl-final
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
#SBATCH --time=00:30:00
#SBATCH --output=xdsl-final-%j.log
set -eo pipefail
PROPAQ_REPO_ROOT="${PROPAQ_REPO_ROOT:-$(pwd)}"
GAP_ROOT="$PROPAQ_REPO_ROOT/benchmarks/xdsl_gap"
BENCH_SRC="${PROPAQ_BENCHMARK_SRC:-$PROPAQ_REPO_ROOT/../bench/propaq-benchmarks/src}"
if [[ -n "${PROPAQ_ENV_SCRIPT:-}" ]]; then source "$PROPAQ_ENV_SCRIPT"; fi
if declare -F deactivate >/dev/null; then deactivate; fi
source "${PROPAQ_VENV_ACTIVATE:-$PROPAQ_REPO_ROOT/.venv/bin/activate}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=64
export PROPAQ_SOURCE_DIR="${PROPAQ_SOURCE_DIR:-$GAP_ROOT/candsrc}"
export PROPAQ_CACHE_DIR="$GAP_ROOT/cache-candidate-amd20" PROPAQ_BUILD_JOBS=8 PROPAQ_BUILD_MEMORY_MIB=16000 CARGO_NET_OFFLINE=true
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS PROPAQ_ENGINE_DEBUG
hostname
lscpu | rg 'Model name|Socket|Core\(s\)'
rg Cpus_allowed_list /proc/self/status
cd "$GAP_ROOT"
test -f "$GAP_ROOT/ready-final"
export GAP_WHOLE_REPEATS=1
for variant in candidate final; do
    export PYTHONPATH="$GAP_ROOT/stage:$BENCH_SRC"
    if test "$variant" = candidate; then export PYTHONPATH="$GAP_ROOT/candidate:$BENCH_SRC"; fi
    tag="$variant-$SLURM_JOB_ID-$(date +%s)"
    python -u -P compare.py "$tag" > "$tag.log" 2>&1
done
