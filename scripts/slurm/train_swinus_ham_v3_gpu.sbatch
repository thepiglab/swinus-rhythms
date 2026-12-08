#!/usr/bin/env bash
#SBATCH --job-name=swinus-ham-v3-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
SNAP_DIR="${SWINUS_SNAP_DIR:?Set SWINUS_SNAP_DIR}"
source "${SNAP_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${SNAP_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXTRA=()
if [ -n "${SWINUS_INIT_V2_CKPT:-}" ]; then
  EXTRA+=(--init-from-v2-ckpt "${SWINUS_INIT_V2_CKPT}")
fi
if [ -n "${SWINUS_TEACHER_CKPT:-}" ]; then
  EXTRA+=(--teacher-ckpt "${SWINUS_TEACHER_CKPT}" --kd-weight "${SWINUS_KD_W:-0.50}")
fi

"${SWINUS_PY:-python3}" -u -m swinus_rhythms.models.swinus_ham_v3 \
  --store-dir "${SWINUS_STORE_DIR:?Set SWINUS_STORE_DIR}" \
  --out-dir "${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}" \
  --model-name "${SWINUS_MODEL_NAME:?Set SWINUS_MODEL_NAME}" \
  --arch "${SWINUS_ARCH:?Set SWINUS_ARCH}" \
  --hf-repo "${SWINUS_HF_REPO:-mistralai/Timestral-209M}" \
  --cadence-s "${SWINUS_CADENCE_S:-10}" \
  --ctx-len "${SWINUS_CTX_LEN:-1440}" \
  --origin-ctx-len "${SWINUS_ORIGIN_CTX_LEN:-360}" \
  --hor-len "${SWINUS_HOR_LEN:-180}" \
  --train-stride "${SWINUS_TRAIN_STRIDE:-12}" \
  --train-max-origins-per-rec "${SWINUS_TRAIN_MAX_ORIG:-64}" \
  --val-stride "${SWINUS_VAL_STRIDE:-90}" \
  --cuff-interval-steps "${SWINUS_CUFF_INT:-90}" \
  --d-model "${SWINUS_D_MODEL:-256}" \
  --depth "${SWINUS_DEPTH:-5}" \
  --n-heads "${SWINUS_N_HEADS:-8}" \
  --patch-len "${SWINUS_PATCH_LEN:-12}" \
  --edge-mixer "${SWINUS_EDGE_MIXER:-standard}" \
  --ark-kv-frac "${SWINUS_ARK_KV_FRAC:-0.15}" \
  --moe-experts "${SWINUS_MOE_EXPERTS:-8}" \
  --moe-top-k "${SWINUS_MOE_TOPK:-2}" \
  --moe-aux-w "${SWINUS_MOE_AUX_W:-0.02}" \
  --drop "${SWINUS_DROP:-0.08}" \
  --train-last-layers "${SWINUS_TRAIN_LAST:-6}" \
  --dora-rank "${SWINUS_DORA_R:-16}" \
  --dora-alpha "${SWINUS_DORA_ALPHA:-32}" \
  --dora-scope "${SWINUS_DORA_SCOPE:-attn}" \
  --dora-dropout "${SWINUS_DORA_DROP:-0.05}" \
  --batch-pairs "${SWINUS_BATCH_PAIRS:-6}" \
  --grad-accum "${SWINUS_ACCUM:-4}" \
  --steps "${SWINUS_STEPS:-2000}" \
  --eval-every "${SWINUS_EVAL_EVERY:-400}" \
  --lr "${SWINUS_LR:-6.0e-5}" \
  --head-lr "${SWINUS_HEAD_LR:-3.5e-4}" \
  --dora-lr "${SWINUS_DORA_LR:-1.2e-4}" \
  --weight-decay "${SWINUS_WD:-0.02}" \
  --anchor-wd "${SWINUS_ANCHOR_WD:-0.20}" \
  --optimizer "${SWINUS_OPT:-cautious_normuon}" \
  --muon-lr-mult "${SWINUS_MUON_MULT:-1.5}" \
  --ema-decay "${SWINUS_EMA:-0.990}" \
  --calib-w "${SWINUS_CALIB_W:-0.08}" \
  --antilag-w "${SWINUS_ANTILAG_W:-0.50}" \
  --timing-w "${SWINUS_TIMING_W:-0.40}" \
  --phase-w "${SWINUS_PHASE_W:-0.65}" \
  --seed "${SWINUS_SEED:-2026}" \
  "${EXTRA[@]}"
