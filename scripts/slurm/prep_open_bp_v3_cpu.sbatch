#!/usr/bin/env bash
#SBATCH --job-name=swinus-prep-open-v3-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

RAW="${SWINUS_DATA_DIR}/raw_open"
STORES="${SWINUS_DATA_DIR}/stores"

echo "=== 1. Extract cerebral_vasoreg_diabetes (147 Labview Tilt/Stand 1000 Hz ECG+ABP) ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.extract_wfdb_sets \
  --dataset cerebral_vasoreg_diabetes \
  --raw-root "${RAW}/cerebral_vasoreg_diabetes/Data/Labview" \
  --out-root "${STORES}/cerebral_vasoreg_diabetes" \
  --workers 8

echo "=== 2. Extract erlangen_radar_tfm (30 adults x Resting/Valsalva/Tilt CNAP BP + 2-lead ECG) ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.extract_open_bp_extra \
  --dataset erlangen_radar_tfm \
  --raw-root "${RAW}/erlangen_radar_tfm" \
  --out-root "${STORES}/erlangen_radar_tfm"

echo "=== 3. Extract bp_graphene_bioz (Handgrip & Cold Pressor Finapres BP + PPG) ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.extract_open_bp_extra \
  --dataset bp_graphene_bioz \
  --raw-root "${RAW}/bp_graphene_bioz" \
  --out-root "${STORES}/bp_graphene_bioz"

echo "[prep_open_bp_v3_cpu] ALL 3 AMBULATORY CONTINUOUS BP COHORTS EXTRACTED!"
