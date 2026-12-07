#!/usr/bin/env bash
#SBATCH --job-name=swinus-stream-vital-smoke-cpu
#SBATCH --account=YOUR_ACCOUNT
# #SBATCH --qos=YOUR_QOS  # Optional: uncomment if your cluster requires a QOS
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
REPO_DIR="${SWINUS_REPO_DIR:-${SWINUS_SNAP_DIR:-$PWD}}"
source "${REPO_DIR}/scripts/slurm/env.sh"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

echo "=== Unit tests pre-flight on SLURM CPU node ==="
"${SWINUS_PY}" -m unittest discover -s "${REPO_DIR}/tests" -v

echo "=== Check vitaldb package ==="
"${SWINUS_PY}" -c "import vitaldb, scipy, numpy; print('vitaldb:', vitaldb.__file__, 'scipy:', scipy.__version__, 'numpy:', numpy.__version__)"

echo "=== 5-file smoke stream: VitalDB ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.stream_vital \
  --dataset vitaldb \
  --out-root "${SWINUS_DATA_DIR}/stores/vitaldb" \
  --shard-idx 0 --num-shards 16 --max-files 5

echo "=== 5-file smoke stream: Barcelona SICU ==="
"${SWINUS_PY}" -u -m swinus_rhythms.ingest.stream_vital \
  --dataset barcelona \
  --out-root "${SWINUS_DATA_DIR}/stores/barcelona" \
  --shard-idx 0 --num-shards 16 --max-files 5
