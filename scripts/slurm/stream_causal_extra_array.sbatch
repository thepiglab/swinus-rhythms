#!/usr/bin/env bash
#SBATCH --job-name=swinus-causal-extra-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
source "${SWINUS_ENV_SCRIPT:-scripts/slurm/env.sh}"
export PYTHONPATH="${SWINUS_CODE_DIR:-.}/src:${PYTHONPATH:-}"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

"${SWINUS_PY:-python3}" -u -m swinus_rhythms.ingest.stream_causal_extra \
  --dataset "${SWINUS_DATASET:?Set SWINUS_DATASET (vitaldb or barcelona)}" \
  --store-root "${SWINUS_STORE_ROOT:?Set SWINUS_STORE_ROOT}" \
  --shard-id "${SLURM_ARRAY_TASK_ID:-0}" \
  --num-shards "${SWINUS_NUM_SHARDS:-32}"
