#!/usr/bin/env bash
#SBATCH --job-name=swinus-w1-shootout-gpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
STORE_DIR="${SWINUS_STORE_DIR:?Set SWINUS_STORE_DIR}"
OUT_DIR="${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}"
CADENCE="${SWINUS_CADENCE:-10s}"
CTX_LEN="${SWINUS_CTX_LEN:-360}"
HOR_LEN="${SWINUS_HOR_LEN:-180}"
STRIDE="${SWINUS_STRIDE:-90}"
CUFF_INT="${SWINUS_CUFF_INT:-90}"
BS="${SWINUS_BS:-32}"

source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"${SWINUS_PY}" -u -m swinus_rhythms.models.swinus_baselines_zs \
  --store-dir "${STORE_DIR}" \
  --out-dir "${OUT_DIR}" \
  --cadence-tag "${CADENCE}" \
  --ctx-len "${CTX_LEN}" \
  --hor-len "${HOR_LEN}" \
  --stride "${STRIDE}" \
  --cuff-interval-steps "${CUFF_INT}" \
  --batch-size "${BS}"
