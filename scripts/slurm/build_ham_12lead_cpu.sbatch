#!/usr/bin/env bash
#SBATCH --job-name=swinus-build-ham-12lead-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

echo "=== Building 125 Hz Zero-Leakage 12-Lead ECG Store (PTB-XL CC BY 4.0 + MIMIC-IV-ECG + INCART + ext_PTB) ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.build_ham_12lead \
  --raw-dir ${SWINUS_DATA_DIR}/raw_open \
  --mimic-ecg-dir ${SWINUS_MIMIC_IV_ECG_DIR:-${SWINUS_DATA_DIR}/raw_open/mimic-iv-ecg} \
  --mimic4wdb-dir ${SWINUS_MIMIC4WDB_DIR:-${SWINUS_DATA_DIR}/raw_open/mimic4wdb} \
  --out-dir ${SWINUS_DATA_DIR}/unified_v3_ham/wav_125hz_12lead \
  --mimic-max-records 60000 \
  --mimic-max-per-patient 2 \
  --incart-max-chunks 40 \
  --ptbdb-max-chunks 4 \
  --s3-workers 24 \
  --cpu-workers 28

echo "[build_ham_12lead_cpu] wav_125hz_12lead READY!"
