#!/usr/bin/env bash
#SBATCH --job-name=swinus-ham-wav14l-gpu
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
OUT_DIR="${SWINUS_OUT_DIR:?Set SWINUS_OUT_DIR}"
MODEL_NAME="${SWINUS_MODEL_NAME:-swinus-ham-wav14l-55m}"

source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXTRA=()
if [ -n "${SWINUS_WAV_HAM_DIR:-}" ]; then
  EXTRA+=(--wav-ham-dir "${SWINUS_WAV_HAM_DIR}")
fi
if [ -n "${SWINUS_WAV_12LEAD_DIR:-}" ]; then
  EXTRA+=(--wav-12lead-dir "${SWINUS_WAV_12LEAD_DIR}")
fi
if [ -n "${SWINUS_TEACHER_CKPT:-}" ]; then
  EXTRA+=(--teacher-ckpt "${SWINUS_TEACHER_CKPT}" --kd-weight "${SWINUS_KD_W:-0.45}")
fi
if [ "${SWINUS_EXPORT_ONNX:-0}" = "1" ]; then
  EXTRA+=(--export-onnx)
fi

"${SWINUS_PY}" -u -m swinus_rhythms.models.swinus_ham_wav \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  --d-model "${SWINUS_D_MODEL:-512}" \
  --depth "${SWINUS_DEPTH:-10}" \
  --n-heads "${SWINUS_N_HEADS:-8}" \
  --drop "${SWINUS_DROP:-0.08}" \
  --icu-frac "${SWINUS_ICU_FRAC:-0.55}" \
  --weight-decay "${SWINUS_WD:-0.03}" \
  --ema-decay "${SWINUS_EMA:-0.995}" \
  --batch-size "${SWINUS_BS:-64}" \
  --steps "${SWINUS_STEPS:-12000}" \
  --eval-every "${SWINUS_EVAL_EVERY:-1500}" \
  --lr "${SWINUS_LR:-6e-4}" \
  --optimizer "${SWINUS_OPT:-cautious_normuon}" \
  --prior-version "${SWINUS_PRIOR_VERSION:-v3}" \
  --seed "${SWINUS_SEED:-2026}" \
  "${EXTRA[@]}"
