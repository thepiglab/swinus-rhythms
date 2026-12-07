# SLURM HPC Templates

This directory provides portable SLURM batch templates for dataset ingestion, unified store construction, model training, distillation, ONNX export, and validation auditing on any SLURM-managed cluster.

## Setup

1. Copy the example environment file and configure paths for your cluster:

   ```bash
   cp scripts/slurm/env.sh.example scripts/slurm/env.local.sh
   ```

   `scripts/slurm/env.local.sh` is gitignored so local paths never enter version control.

2. Create a local `logs/` directory (also gitignored):

   ```bash
   mkdir -p logs
   ```

3. Override `--account`, `--partition`, and (optionally) `--qos` at submission time, or edit your local copies:

   ```bash
   sbatch \
     --account=my_hpc_account \
     --partition=gpu \
     --export=ALL,SWINUS_STORE_DIR=/path/to/data/unified_v3_ham/store_1m,SWINUS_OUT_DIR=/path/to/runs/ham_1m,SWINUS_MODEL_NAME=swinus-ham-trend-1.5b-1m,SWINUS_ARCH=ham_chronos3_dora \
     scripts/slurm/train_swinus_ham_trend_gpu.sbatch
   ```

## Template Inventory

- **Data acquisition & extraction:** `dl_s3_open.sbatch`, `dl_physionet_polite.sbatch`, `dl_zenodo_figshare.sbatch`, `dl_mimic3_1hz.sbatch`, `stream_vital_smoke.sbatch`, `stream_vital_array.sbatch`, `stream_barcelona_array.sbatch`, `prep_wfdb_open.sbatch`, `prep_open_bp_v3_cpu.sbatch`
- **Zero-leakage unified stores:** `build_unified_store.sbatch`, `build_unified_ham_cpu.sbatch`, `build_ham_12lead_cpu.sbatch`
- **Training & distillation:** `wave1_shootout_gpu.sbatch`, `train_swinus_jepa_gpu.sbatch`, `train_swinus_forecaster_gpu.sbatch`, `distill_swinus_edge_gpu.sbatch`, `train_swinus_ham_trend_gpu.sbatch`, `train_swinus_ham_wav_gpu.sbatch`
- **Evaluation, export & backup:** `eval_locked_gpu.sbatch`, `eval_val_cqr_suite_gpu.sbatch`, `export_edge_onnx_cpu.sbatch`, `push_hf.sbatch`
