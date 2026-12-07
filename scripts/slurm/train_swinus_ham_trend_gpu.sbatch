#!/usr/bin/env bash
#SBATCH --job-name=swinus-ham-trend-gpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
STORE_DIR="${SWINUS_STORE_DIR:?Set SWINUS_STORE_DIR}"
OUT_DIR="${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}"
MODEL_NAME="${SWINUS_MODEL_NAME:?Set SWINUS_MODEL_NAME}"
ARCH="${SWINUS_ARCH:?Set SWINUS_ARCH}"

source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXTRA=()
if [ -n "${SWINUS_TEACHER_CKPT:-}" ]; then
  EXTRA+=(--teacher-ckpt "${SWINUS_TEACHER_CKPT}" --kd-weight "${SWINUS_KD_W:-0.50}")
fi
if [ "${SWINUS_EXPORT_ONNX:-0}" = "1" ]; then
  EXTRA+=(--export-onnx)
fi

"${SWINUS_PY}" -u -m swinus_rhythms.models.swinus_ham_trend \
  --store-dir "${STORE_DIR}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  --arch "${ARCH}" \
  --hf-repo "${SWINUS_HF_REPO:-amazon/chronos-3-large}" \
  --ctx-len "${SWINUS_CTX_LEN:-720}" \
  --origin-ctx-len "${SWINUS_ORIGIN_CTX_LEN:-0}" \
  --hor-len "${SWINUS_HOR_LEN:-180}" \
  --train-stride "${SWINUS_TRAIN_STRIDE:-24}" \
  --train-max-origins-per-rec "${SWINUS_TRAIN_MAX_ORIG:-64}" \
  --val-stride "${SWINUS_VAL_STRIDE:-90}" \
  --cuff-interval-steps "${SWINUS_CUFF_INT:-90}" \
  --d-model "${SWINUS_D_MODEL:-256}" \
  --depth "${SWINUS_DEPTH:-5}" \
  --n-heads "${SWINUS_N_HEADS:-8}" \
  --patch-len "${SWINUS_PATCH_LEN:-12}" \
  --chunk-size "${SWINUS_CHUNK_SIZE:-12}" \
  --drop "${SWINUS_DROP:-0.08}" \
  --train-last-layers "${SWINUS_TRAIN_LAST:-6}" \
  --dora-rank "${SWINUS_DORA_R:-16}" \
  --dora-alpha "${SWINUS_DORA_ALPHA:-32}" \
  --dora-scope "${SWINUS_DORA_SCOPE:-attn}" \
  --dora-dropout "${SWINUS_DORA_DROP:-0.05}" \
  --batch-size "${SWINUS_BS:-12}" \
  --grad-accum "${SWINUS_ACCUM:-4}" \
  --steps "${SWINUS_STEPS:-3500}" \
  --eval-every "${SWINUS_EVAL_EVERY:-700}" \
  --lr "${SWINUS_LR:-1.5e-4}" \
  --head-lr "${SWINUS_HEAD_LR:-6e-4}" \
  --dora-lr "${SWINUS_DORA_LR:-3e-4}" \
  --weight-decay "${SWINUS_WD:-0.02}" \
  --anchor-wd "${SWINUS_ANCHOR_WD:-0.10}" \
  --optimizer "${SWINUS_OPT:-cautious_normuon}" \
  --muon-lr-mult "${SWINUS_MUON_MULT:-1.5}" \
  --ema-decay "${SWINUS_EMA:-0.992}" \
  --calib-w "${SWINUS_CALIB_W:-0.06}" \
  --seed "${SWINUS_SEED:-2026}" \
  "${EXTRA[@]}"
