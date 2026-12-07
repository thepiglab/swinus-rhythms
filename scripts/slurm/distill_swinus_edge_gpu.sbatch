#!/usr/bin/env bash
#SBATCH --job-name=swinus-distill-edge-gpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
STORE_DIR="${SWINUS_STORE_DIR:?Set SWINUS_STORE_DIR}"
OUT_DIR="${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}"
MODEL_NAME="${SWINUS_MODEL_NAME:-swinus-edge-5m}"

source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXTRA=()
if [ -n "${SWINUS_TEACHER_CKPT:-}" ]; then
  EXTRA+=(--teacher-ckpt "${SWINUS_TEACHER_CKPT}")
fi
if [ -n "${SWINUS_AUX_STORE:-}" ]; then
  EXTRA+=(--aux-store-dir "${SWINUS_AUX_STORE}" --aux-frac "${SWINUS_AUX_FRAC:-0.18}")
fi
if [ "${SWINUS_CDF_HYPO:-0}" = "1" ]; then
  EXTRA+=(--cdf-hypo-prior)
fi

"${SWINUS_PY}" -u -m swinus_rhythms.models.swinus_edge \
  --store-dir "${STORE_DIR}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  --ctx-len "${SWINUS_CTX_LEN:-360}" \
  --origin-ctx-len "${SWINUS_ORIGIN_CTX_LEN:-0}" \
  --hor-len "${SWINUS_HOR_LEN:-180}" \
  --cuff-prob "${SWINUS_CUFF_PROB:-0.35}" \
  --train-stride "${SWINUS_TRAIN_STRIDE:-12}" \
  --train-max-origins-per-rec "${SWINUS_TRAIN_MAX_ORIG:-160}" \
  --val-stride "${SWINUS_VAL_STRIDE:-90}" \
  --cuff-interval-steps "${SWINUS_CUFF_INT:-90}" \
  --d-model "${SWINUS_D_MODEL:-192}" \
  --depth "${SWINUS_DEPTH:-4}" \
  --n-heads "${SWINUS_N_HEADS:-4}" \
  --patch-len "${SWINUS_PATCH_LEN:-12}" \
  --drop "${SWINUS_DROP:-0.08}" \
  --weight-decay "${SWINUS_WD:-0.03}" \
  --ema-decay "${SWINUS_EMA:-0.995}" \
  --calib-w "${SWINUS_CALIB_W:-0.10}" \
  --batch-size "${SWINUS_BS:-64}" \
  --steps "${SWINUS_STEPS:-6000}" \
  --eval-every "${SWINUS_EVAL_EVERY:-1000}" \
  --lr "${SWINUS_LR:-8e-4}" \
  --optimizer "${SWINUS_OPT:-cautious_normuon}" \
  --kd-weight "${SWINUS_KD_W:-0.55}" \
  "${EXTRA[@]}"
