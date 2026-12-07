#!/usr/bin/env bash
#SBATCH --job-name=swinus-prep-wfdb-open-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

RAW="${SWINUS_DATA_DIR}/raw_open"
STORES="${SWINUS_DATA_DIR}/stores"

for pair in \
  "mghdb:${RAW}/mghdb" \
  "autonomic_aging:${RAW}/autonomic_aging" \
  "auricle:${RAW}/auricle" \
  "slpdb:${RAW}/slpdb" \
  "prcp:${RAW}/prcp" \
  "mimic4wdb:${SWINUS_MIMIC4WDB_DIR:-${SWINUS_DATA_DIR}/raw_open/mimic4wdb}" \
  "charisdb:${SWINUS_CHARIS_DIR:-${SWINUS_DATA_DIR}/raw_open/charisdb}"; do
  ds="${pair%%:*}"
  src="${pair#*:}"
  if [ -d "${src}" ]; then
    echo "=== Extracting WFDB dataset: ${ds} from ${src} ==="
    "${SWINUS_PY}" -u -m swinus_rhythms.ingest.extract_wfdb_sets \
      --dataset "${ds}" \
      --raw-root "${src}" \
      --out-root "${STORES}/${ds}" \
      --workers 14 \
      --max-hours 12.0
  else
    echo "SKIP missing ${ds}: ${src}"
  fi
done
echo "ALL WFDB OPEN EXTRACTS COMPLETE."
