#!/usr/bin/env bash
#SBATCH --job-name=swinus-build-v4-causal-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
source "${SWINUS_ENV_SCRIPT:-scripts/slurm/env.sh}"
export PYTHONPATH="${SWINUS_CODE_DIR:-.}/src:${PYTHONPATH:-}"

EXTRA=()
if [ -n "${SWINUS_MIMIC3_DIR:-}" ]; then
  EXTRA+=(--mimic3-dir "${SWINUS_MIMIC3_DIR}")
fi

"${SWINUS_PY:-python3}" -u -m swinus_rhythms.ingest.build_unified_causal \
  --stores-root "${SWINUS_STORES_ROOT:?Set SWINUS_STORES_ROOT}" \
  --out-dir "${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}" \
  --workers "${SLURM_CPUS_PER_TASK:-16}" \
  "${EXTRA[@]}"
