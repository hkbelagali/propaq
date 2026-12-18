#!/bin/bash
#SBATCH --job-name=generic-large-regression
#SBATCH --account=data-machine
#SBATCH --partition=data-machine
#SBATCH --nodelist=acm-071
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=benchmarks/generic_scaling/results/round5/trajectory-%j.log
set -eo pipefail
source "${PROPAQ_ENV_SCRIPT:?set the environment script}"
source "${PROPAQ_VENV_ACTIVATE:?set the environment activation script}"
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
unset PROPAQ_WORKER_STATS PROPAQ_ENGINE_DEBUG
base=benchmarks/generic_scaling
fixture="${PROPAQ_LARGE_BASIS_FILE:?set the original workload basis file}"
block=0
for variant in control swap chunk chunk swap control; do
    case "$variant" in
        control) runtime="$base/round4-python-final.so" ;;
        *) runtime="$base/round5/$variant.so" ;;
    esac
    python -u -m benchmarks.generic_scaling.large_trajectory \
        --runtime "$runtime" --basis-file "$fixture" --workers 64 --steps 6 \
        --tag "$variant" --repeats 1 \
        --output "$base/results/round5/short-$SLURM_JOB_ID-$block-$variant.jsonl"
    block=$((block + 1))
done
date -u > "$base/results/round5/short-$SLURM_JOB_ID.complete.log"
python - "$base/results/round5" "$SLURM_JOB_ID" <<'PY'
import json
import statistics
import sys
from pathlib import Path

folder, job = Path(sys.argv[1]), sys.argv[2]
samples = {}
for path in folder.glob(f"short-{job}-*.jsonl"):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "seconds" in row:
            samples.setdefault(row["tag"], []).append(row)
assert set(samples) == {"control", "swap", "chunk"}
assert all(len(rows) == 2 for rows in samples.values())
control = samples["control"][0]
for rows in samples.values():
    for row in rows:
        assert row["host"] == control["host"]
        assert row["basis_sha256"] == control["basis_sha256"]
        assert row["runner_sha256"] == control["runner_sha256"]
        assert row["final_terms"] == control["final_terms"]
        assert abs(row["expectation"] - control["expectation"]) < 1e-12
medians = {name: statistics.median(row["seconds"] for row in rows) for name, rows in samples.items()}
(folder / f"short-{job}-summary.json").write_text(json.dumps({"medians": medians, "samples": samples}, indent=2))
assert medians["chunk"] < medians["control"], "candidate did not improve the short trajectory"
PY
for variant in control chunk; do
    case "$variant" in
        control) runtime="$base/round4-python-final.so" ;;
        *) runtime="$base/round5/$variant.so" ;;
    esac
    python -u -m benchmarks.generic_scaling.large_trajectory \
        --runtime "$runtime" --basis-file "$fixture" --workers 64 --steps 20 \
        --tag "$variant" --repeats 1 \
        --log "$base/results/round5/gates-$SLURM_JOB_ID-$variant.jsonl" \
        --output "$base/results/round5/large-$SLURM_JOB_ID-$variant.jsonl"
done
date -u > "$base/results/round5/large-$SLURM_JOB_ID.complete.log"
