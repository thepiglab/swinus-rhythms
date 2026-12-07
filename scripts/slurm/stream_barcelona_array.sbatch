#!/usr/bin/env bash
#SBATCH --job-name=swinus-stream-barcelona-arr-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-31
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
NUM_SHARDS="${SWINUS_NUM_SHARDS:-32}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

"${SWINUS_PY}" -u -m swinus_rhythms.ingest.stream_vital \
  --dataset barcelona \
  --out-root "${SWINUS_DATA_DIR}/stores/barcelona" \
  --shard-idx "${SLURM_ARRAY_TASK_ID}" \
  --num-shards "${NUM_SHARDS}"
