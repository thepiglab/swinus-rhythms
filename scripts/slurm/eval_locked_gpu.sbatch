#!/usr/bin/env bash
#SBATCH --job-name=swinus-eval-locked-gpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXTRA=()
if [ "${SWINUS_BLIND_CONTROLS:-1}" = "1" ]; then
  EXTRA+=(--run-blind-controls)
fi
if [ "${SWINUS_UNLOCK_SINGLE_LOOK:-0}" = "1" ]; then
  EXTRA+=(--unlock-final-single-look)
fi

"${SWINUS_PY}" -u -m swinus_rhythms.eval_locked \
  --ckpt "${SWINUS_CKPT:?Set SWINUS_CKPT}" \
  --store-dir "${SWINUS_STORE_DIR:?Set SWINUS_STORE_DIR}" \
  --out-json "${SWINUS_OUT_JSON:?Set SWINUS_OUT_JSON}" \
  --splits "${SWINUS_SPLITS:-val}" \
  --val-stride "${SWINUS_VAL_STRIDE:-90}" \
  --batch-size "${SWINUS_BS:-32}" \
  --n-boot "${SWINUS_N_BOOT:-500}" \
  "${EXTRA[@]}"
