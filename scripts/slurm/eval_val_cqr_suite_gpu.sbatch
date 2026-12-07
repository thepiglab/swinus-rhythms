#!/usr/bin/env bash
#SBATCH --job-name=swinus-val-cqr-audit-gpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Strictly VALIDATION-ONLY (test_locked=True!) post-hoc Mondrian CQR + patient-clustered 95% bootstrap CI audit
# across our top single-model champions on 10s, 1m, and 4h!
set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATA="${SWINUS_DATA_DIR}/unified_v2"
RUN8="${SWINUS_RUNS_DIR}/wave8_v2"
RUN9="${SWINUS_RUNS_DIR}/wave9_v2"
RUN10="${SWINUS_RUNS_DIR}/wave10_v2"
OUT="${SWINUS_RUNS_DIR}/val_cqr_audit"
mkdir -p "$OUT"

run_one() {
  local tag="$1" ckpt="$2" store="$3" vstride="$4" bs="$5"
  echo "=== AUDITING ${tag} (test_locked=True, val only) ==="
  "${SWINUS_PY}" -u -m swinus_rhythms.eval_locked \
    --ckpt "${ckpt}" \
    --store-dir "${store}" \
    --out-json "${OUT}/cqr_val_${tag}.json" \
    --splits val \
    --val-stride "${vstride}" \
    --batch-size "${bs}" \
    --n-boot 1000 \
    --run-blind-controls
}

run_one "c3-1.5b-lc4h-10s"      "${RUN8}/swinus-chronos3-1.5b-lc4h-10s-cnm/swinus-chronos3-1.5b-lc4h-10s-cnm_best.pt"          "${DATA}/store_10s" 90 16
run_one "edge-14m-v3-10s"       "${RUN9}/swinus-edge-14m-v3-10s/swinus-edge-14m-v3-10s_best.pt"                                "${DATA}/store_10s" 90 64
run_one "c3-1.5b-lc24h-1m-v2"   "${RUN9}/swinus-chronos3-1.5b-lc24h-1m-v2-cnm/swinus-chronos3-1.5b-lc24h-1m-v2-cnm_best.pt"    "${DATA}/store_1m"  30 16
run_one "edge-14m-v3-1m"        "${RUN9}/swinus-edge-14m-v3-1m/swinus-edge-14m-v3-1m_best.pt"                                  "${DATA}/store_1m"  30 64
run_one "c3-1.5b-lc24h-4h-v3"   "${RUN10}/swinus-chronos3-1.5b-lc24h-4h-v3-cnm/swinus-chronos3-1.5b-lc24h-4h-v3-cnm_best.pt"   "${DATA}/store_1m"  60 12
run_one "ts209m-lc24h-4h-v2"    "${RUN10}/swinus-timestral-209m-lc24h-4h-v2-cnm/swinus-timestral-209m-lc24h-4h-v2-cnm_best.pt" "${DATA}/store_1m"  60 16
run_one "edge-14m-v3-4h"        "${RUN9}/swinus-edge-14m-v3-4h/swinus-edge-14m-v3-4h_best.pt"                                  "${DATA}/store_1m"  60 64

echo "[val_cqr_audit] ALL 7 CHAMPIONS AUDITED (test_locked=True)!"
