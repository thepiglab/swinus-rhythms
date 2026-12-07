#!/usr/bin/env bash
#SBATCH --job-name=swinus-hf-push-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

"${SWINUS_PY}" -u -m swinus_rhythms.hf_push \
  --run-dir "${SWINUS_RUN_DIR:?Set SWINUS_RUN_DIR}" \
  --repo-slug "${SWINUS_REPO_SLUG:?Set SWINUS_REPO_SLUG}" \
  --title "${SWINUS_TITLE:?Set SWINUS_TITLE}" \
  --summary "${SWINUS_SUMMARY:?Set SWINUS_SUMMARY}"
