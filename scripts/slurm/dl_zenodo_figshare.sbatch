#!/usr/bin/env bash
#SBATCH --job-name=swinus-dl-zenodo-figshare-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

"${SWINUS_PY}" -u -m swinus_rhythms.ingest.web_fetch \
  --out-root "${SWINUS_DATA_DIR}/raw_open" \
  --batch zenodo_figshare
