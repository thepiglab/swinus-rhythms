#!/usr/bin/env bash
#SBATCH --job-name=swinus-edge-onnx-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

"${SWINUS_PY}" -u -m swinus_rhythms.models.swinus_edge \
  --store-dir "${SWINUS_STORE_DIR:-${SWINUS_DATA_DIR}/unified_v1/store_10s}" \
  --out-dir "${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}" \
  --model-name "${SWINUS_MODEL_NAME:?Set SWINUS_MODEL_NAME}" \
  --export-only-ckpt "${SWINUS_CKPT:?Set SWINUS_CKPT}"
