#!/usr/bin/env bash
#SBATCH --job-name=swinus-stream-vital-arr-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
DATASET="${SWINUS_VITAL_DATASET:?Set SWINUS_VITAL_DATASET=vitaldb or barcelona}"
NUM_SHARDS="${SWINUS_NUM_SHARDS:-16}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

"${SWINUS_PY}" -u -m swinus_rhythms.ingest.stream_vital \
  --dataset "${DATASET}" \
  --out-root "${SWINUS_DATA_DIR}/stores/${DATASET}" \
  --shard-idx "${SLURM_ARRAY_TASK_ID}" \
  --num-shards "${NUM_SHARDS}"
