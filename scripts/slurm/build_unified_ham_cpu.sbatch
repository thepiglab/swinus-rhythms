#!/usr/bin/env bash
#SBATCH --job-name=swinus-build-ham-v3-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

STORES="${SWINUS_DATA_DIR}/stores"
OUT="${SWINUS_DATA_DIR}/unified_v3_ham"

echo "=== STEP 1: Extract Strictly Causal 1 Hz ECG Electrophysiology + PTT Tracks Across All 12,400+ Cases ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.extract_ecg_tracks \
  --stores-root "${STORES}" \
  --workers 30

echo "=== STEP 2: Build Zero-Leakage 24-Channel unified_v3_ham (store_10s, store_1m, wav_125hz_ham) ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.build_unified_ham \
  --stores-root "${STORES}" \
  --out-dir "${OUT}" \
  --workers 24 \
  --max-wav-chunks-per-case 16

echo "[build_unified_ham_cpu] unified_v3_ham READY at ${OUT}!"
