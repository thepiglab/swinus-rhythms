#!/usr/bin/env bash
#SBATCH --job-name=swinus-prep-unified-v1-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
OUT_SUB="${SWINUS_UNIFIED_OUT:-unified_v1}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

"${SWINUS_PY}" -u -m swinus_rhythms.ingest.build_unified_store \
  --stores-root "${SWINUS_DATA_DIR}/stores" \
  --out-root "${SWINUS_DATA_DIR}/${OUT_SUB}" \
  --workers 14 \
  --max-wav-chunks-per-case "${SWINUS_MAX_WAV_CHUNKS:-20}"
