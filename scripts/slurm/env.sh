#!/usr/bin/env bash
# Portable SLURM runtime environment template for swinus-rhythms.
# Copy `env.sh.example` to `env.local.sh` (gitignored) or point `SWINUS_ENV_LOCAL`
# to your cluster-specific override file before submitting jobs.

set -euo pipefail
ulimit -c 0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SWINUS_REPO_DIR="${SWINUS_REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

# Load optional site-local overrides (gitignored)
if [[ -n "${SWINUS_ENV_LOCAL:-}" && -f "${SWINUS_ENV_LOCAL}" ]]; then
  # shellcheck disable=SC1090
  source "${SWINUS_ENV_LOCAL}"
elif [[ -f "${SCRIPT_DIR}/env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/env.local.sh"
fi

# Configurable workspace directories (override in env.local.sh or environment)
export SWINUS_ROOT="${SWINUS_ROOT:-${SWINUS_REPO_DIR}}"
export SWINUS_DATA_DIR="${SWINUS_DATA_DIR:-${SWINUS_ROOT}/data}"
export SWINUS_DATA="${SWINUS_DATA_DIR}"
export SWINUS_RUNS_DIR="${SWINUS_RUNS_DIR:-${SWINUS_ROOT}/runs}"
export SWINUS_RUNS="${SWINUS_RUNS_DIR}"
export SWINUS_LOGS_DIR="${SWINUS_LOGS_DIR:-${SWINUS_ROOT}/logs}"
export SWINUS_CACHE_DIR="${SWINUS_CACHE_DIR:-${SWINUS_ROOT}/cache}"
export SWINUS_THIRD_PARTY="${SWINUS_THIRD_PARTY:-${SWINUS_ROOT}/third_party}"

# Node-local fast scratch (avoids network-filesystem SQLite/tmp contention)
export SWINUS_LOCAL_TMP="${SLURM_TMPDIR:-/tmp}/swinus_${USER:-user}_${SLURM_JOB_ID:-$$}"
mkdir -p "${SWINUS_LOCAL_TMP}/xdg" "${SWINUS_LOCAL_TMP}/mpl"
export TMPDIR="${TMPDIR:-${SWINUS_LOCAL_TMP}}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${SWINUS_LOCAL_TMP}/xdg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SWINUS_LOCAL_TMP}/mpl}"

# Hugging Face cache (defaults to $SWINUS_CACHE_DIR/hf if not already set)
export HF_HOME="${HF_HOME:-${SWINUS_CACHE_DIR}/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"

# Python interpreter (prefers SWINUS_PY, then project .venv/venv, then python3)
if [[ -z "${SWINUS_PY:-}" ]]; then
  if [[ -x "${SWINUS_ROOT}/.venv/bin/python" ]]; then
    export SWINUS_PY="${SWINUS_ROOT}/.venv/bin/python"
  elif [[ -x "${SWINUS_ROOT}/venv/bin/python" ]]; then
    export SWINUS_PY="${SWINUS_ROOT}/venv/bin/python"
  else
    export SWINUS_PY="python3"
  fi
fi

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
