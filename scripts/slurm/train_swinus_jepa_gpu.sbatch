#!/usr/bin/env bash
#SBATCH --job-name=swinus-jepa-gpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
WAV_DIR="${SWINUS_WAV_DIR:?Set SWINUS_WAV_DIR}"
OUT_DIR="${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}"
MODEL_NAME="${SWINUS_MODEL_NAME:-swinus-jepa-25m}"
STAGE="${SWINUS_STAGE:?Set SWINUS_STAGE=teacher or student}"

source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1

EXTRA_ARGS=()
if [ -n "${SWINUS_TEACHER_CKPT:-}" ]; then
  EXTRA_ARGS+=(--teacher-ckpt "${SWINUS_TEACHER_CKPT}")
fi
if [ "${SWINUS_USE_PTT:-0}" = "1" ]; then
  EXTRA_ARGS+=(--use-ptt-physics)
fi
if [ "${SWINUS_USE_MS_STEM:-0}" = "1" ]; then
  EXTRA_ARGS+=(--use-multiscale-stem)
fi
if [ "${SWINUS_USE_SPEC:-0}" = "1" ]; then
  EXTRA_ARGS+=(--use-spectral-phys)
fi
if [ "${SWINUS_USE_XANC:-0}" = "1" ]; then
  EXTRA_ARGS+=(--use-cross-anchor-attn)
fi
if [ -n "${SWINUS_EMA:-}" ]; then
  EXTRA_ARGS+=(--ema-decay "${SWINUS_EMA}")
fi
if [ "${SWINUS_WAV_AUG:-0}" = "1" ]; then
  EXTRA_ARGS+=(--wav-aug)
fi

"${SWINUS_PY}" -u -m swinus_rhythms.models.swinus_jepa \
  --wav-dir "${WAV_DIR}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  --stage "${STAGE}" \
  --d-model "${SWINUS_D_MODEL:-384}" \
  --depth "${SWINUS_DEPTH:-8}" \
  --n-heads "${SWINUS_N_HEADS:-6}" \
  --patch-len "${SWINUS_PATCH_LEN:-25}" \
  --trans-weight "${SWINUS_TRANS_W:-0.0}" \
  --delta-huber-w "${SWINUS_DELTA_HUBER_W:-0.0}" \
  --drop "${SWINUS_DROP:-0.05}" \
  --weight-decay "${SWINUS_WD:-0.02}" \
  --batch-size "${SWINUS_BS:-128}" \
  --steps "${SWINUS_STEPS:-5000}" \
  --eval-every "${SWINUS_EVAL_EVERY:-1000}" \
  --lr "${SWINUS_LR:-6e-4}" \
  --optimizer "${SWINUS_OPT:-normuon}" \
  --muon-lr-mult "${SWINUS_MUON_MULT:-2.0}" \
  --bp-w "${SWINUS_BP_W:-0.40}" \
  --seed "${SWINUS_SEED:-2026}" \
  "${EXTRA_ARGS[@]}"
