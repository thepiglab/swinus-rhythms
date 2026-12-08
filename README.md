# Swinus Rhythms

**General Human Hemodynamic & Cardiac Multimodal Forecasting (`swinus-*` / `HAM`)**

`Swinus Rhythms` is a single-model clinical physiological forecasting framework designed for real-world patient monitoring across intensive care, operating room, and ambulatory settings. It combines multi-horizon **24-channel any-subset vital + ECG electrophysiology forecasting** (`10s / 1m / 4h`) with **14-channel 125 Hz 12-lead ECG + PPG + invasive ABP waveform forecasting**, strict zero-leakage patient-level validation, conformal uncertainty calibration, and a zero-dependency **pure-Rust WebAssembly** browser runtime.

---

## Key Capabilities

### 1. HAM — Hemodynamic & Autonomic Multimodal Forecaster
- **Any-Subset 24-Channel Multi-Horizon Trend Model (`swinus_ham_trend.py`):**
  - Forecasts **Blood Pressure (`MAP`, `SBP`, `DBP` with structural coherence `SBP > MAP > DBP`)**, **Heart Rate (`HR`)**, and **strictly causal 1 Hz ECG electrophysiology (`ECG_ST_MV`, `ECG_QRS_MS`, `ECG_RMSSD`, `ECG_PPG_PTT_MS`)** simultaneously, using any available subset of covariates (`SpO2`, `RESP`, `EtCO2`, `TEMP`, `PPG`, `NIBP`, `CVP`, `HRV/QRS/ST/PTT`).
  - Operates seamlessly under invasive arterial lines, intermittent NIBP cuffs, or **zero-BP (`ecg_only`)** regimes.
  - Outputs calibrated 21-quantile MAP distributions, 7-quantile HR & ECG trajectories, and **9 CDF-anchored clinical alerts** (hypotension `<65` / `<60 mmHg` across short/medium/full horizons, tachycardia `>110 bpm`, bradycardia `<50 bpm`, and acute ST-segment shift `>= 0.10 mV`).
  - Supports four single-model architectures (zero ensembling / zero model soup):
    - `ham_chronos3_dora` (1.5B foundation backbone with DoRA adaptation)
    - `ham_timestral` (209M Apache-2.0 foundation backbone)
    - `ham_deltanet_v2` (60M pure-scratch gated DeltaNet)
    - `ham_edge` (~14M distilled lightweight edge/browser model)
- **Universal 14-Channel 125 Hz Cardiac Waveform Model (`swinus_ham_wav.py`):**
  - Unified 14-channel cardiac space: canonical 12-lead ECG (`I, II, III, aVR, aVL, aVF, V1–V6`) + `PPG` + `ABP` alongside 7 aligned 1 Hz clinical covariates.
  - Shared causal ECG voltage normalization preserving Einthoven & precordial amplitude ratios, trained with explicit **Einthoven / Goldberger lead-physics consistency loss** (`II = I + III`, `aVR + aVL + aVF = 0`).
  - Variable-context forecasting (`6s–24s -> +2.4s–+6s`) supporting full 12-lead forecasting, cross-lead synthesis/forecasting from 1-lead (`II`), 2-lead (`II + V5`), or 6 limb leads, and cuffless `ECG + PPG -> ABP` / `ECG-only -> ABP` estimation.

### 2. Custom Runtimes & Optimization
- **Pure-Rust WebAssembly Inference Engine (`swinus_ham_wasm/`):**
  - Compiles both `HamTrendEngine` (`SWH2`, 24-channel any-subset forecaster) and `HamWav14LEngine` (`SWW2` / `SWW3`, 14-channel 125 Hz 12-lead ECG + PPG + ABP forecaster with causal sub-sample beat-phase prior) into a single **~288 KB `.wasm` binary** with **zero external ML runtime dependencies** (no ONNX Runtime, no PyTorch, no WebGPU required).
  - FP16 binary weight exporter (`scripts/export_ham_wasm.py`) with automated PyTorch-vs-Rust parity tests (`swinus_ham_wasm/tests/parity.rs`) verified across all four distilled models: `swinus-ham-wav14l-14m-edge-v3` (`18.17 MB` `SWW3`, **`4.9e-5`** max abs error, `111 ms`), `swinus-ham-edge-14m-1m-v2` (`13.77 MB` `SWH2`, **`5.5e-4`** max abs error / `1.2 ppm`, `35.5 ms`), `swinus-ham-edge-14m-4h-v2` (`24.50 MB` `SWH2`, **`5.8e-4`** max abs error / `1.6 ppm`, `36.6 ms`), and `swinus-ham-edge-14m-10s` (`20.91 MB` `SWH2`, **`6.7e-4`** max abs error / `2.6 ppm`, `24.8 ms`).
- **Selective INT8 ONNX Edge Export:**
  - Compact `10.4–15.9 MB` quantized CPU models running in `3.3–11.3 ms` single-thread CPU latency (`swinus_ham_trend.py`, `swinus_ham_wav.py`).
- **Custom Second-Order / Orthogonalized Optimizers (`src/swinus_rhythms/optim/`):**
  - **Cautious NorMuon** (`muon.py`) with Polar Express Newton-Schulz orthogonalization and neuron-wise adaptive normalization.
  - **SOAP** (`soap.py`) Kronecker-factored Shampoo-Adam preconditioner with numerically stabilized eigendecomposition fallback.

### 3. Strict ML Best Practices & Zero-Leakage Auditing
- **Patient-Disjoint Splits:** Order-independent deterministic patient-level `train` / `val` / `test` assignment (`src/swinus_rhythms/splits.py`), plus dedicated locked zero-shot external hospital holdouts (`ext_mghdb`, `ext_mimic4`, `ext_auricle`, `ext_charis`, `ext_ptbdb`).
- **Dual Cross-Split Deduplication:** Quantized hemodynamic (`MAP` + `HR`) and 12-lead ECG (`I, II, V5`) BLAKE2b waveform fingerprinting plus cross-dataset 8-digit MIMIC-IV subject exclusion (`scripts/audit_leakage.py`).
- **Validation-Only Selection & Calibration:** Hard `test_locked=True` evaluation gate (`src/swinus_rhythms/eval_locked.py`), post-hoc **Mondrian Conformalized Quantile Regression (CQR)** calibrated strictly on `val` (`Cov90 = 0.900`), and 5 mandatory signal-blind sanity controls (`noise`, `zero`, `mismatch`, `shuffled`, `prior_only`).

---

## Validation Benchmark Summary (`val` Split, `test_locked=True`)

Selected single-model validation checkpoints from `runs_metrics/` (composite hemodynamic score `COMP` combining invasive & cuff-anchored CRPS/MAE/hypotension AUROC; lower is better):

| Cadence / Task | Model (Single Model, No Ensembles) | Val `COMP` | Invasive `MAP` CRPS / MAE + Multimodal Targets | Deployment Footprint |
|---|---|---:|---:|---|
| `10s` (`4h -> +30m`) | **`swinus-ham-trend-1.5b-10s`** | **`4.2914`** | `INV`: `4.121 / 6.80 mmHg`, `HR=4.11`, `ST=0.021 mV`, `QRS=6.06 ms` (`CUFF+ECG 4.547`) | 24-ch HAM Server GPU (`1.5B` DoRA) |
| `10s` (`4h -> +30m`) | `swinus-ham-trend-60m-deltanet-10s` | `4.6380` | `INV`: `4.395` (`< NO_ECG 4.412`), `HR=4.44`, `ST=0.021 mV`, `QRS=6.28 ms` | Pure-scratch Gated DeltaNet (`60M`) |
| `10s` (`4h -> +30m`) | **`swinus-ham-edge-14m-10s`** | **`4.6595`** | `INV`: `4.389 / 7.21 mmHg` (`< NO_ECG 4.393`), `HR=4.54`, `ST=0.022 mV`, `QRS=6.32 ms` | **`14.0 MB` INT8 (`3.3 ms` CPU)** / **`20.9 MB` Rust-WASM `SWH2`** (`24.8 ms`) |
| `10s` (`4h -> +30m`) | `swinus-chronos3-1.5b-lc4h-10s` | `4.4265` | `4.2279` / `6.92 mmHg` (prior BP-only baseline) | Server GPU |
| `1m` (`24h -> +1h`) | **`swinus-ham-trend-209m-1m-cos1k`** | **`3.5345`** | `INV`: `3.405 / 5.39 mmHg` (`cov90=0.908`), `HR=3.23`, `ST=0.024 mV`, `PTT=20.6 ms` | **Apache-2.0** 24-ch HAM (`211M`) |
| `1m` (`24h -> +1h`) | **`swinus-ham-edge-14m-1m-v2`** | **`3.5738`** | `INV`: `3.450 / 5.48 mmHg` (**`cov90=0.900`**, beats old `1.5B` by `-0.196`!), `HR=3.36`, `ST=0.021 mV`, `QRS=5.70 ms` | **`10.4 MB` INT8 (`4.1 ms` CPU)** / **`13.8 MB` Rust-WASM `SWH2`** (`35.5 ms`) |
| `1m` (`24h -> +1h`) | `swinus-chronos3-1.5b-lc24h-1m-v2` | `3.7693` | `3.6785` / `5.98 mmHg` (prior BP-only baseline) | Server GPU (`Onset65 0.863`) |
| `4h` (`24h -> +4h`) | **`swinus-ham-trend-209m-4h-cos900`** | **`4.3817`** | `INV`: `4.290 / 6.99 mmHg` (`cov90=0.894`, beats `NO_ECG 4.312`), `HR=4.65`, `PTT=21.0 ms` | **Apache-2.0** 24-ch HAM (`211M`) |
| `4h` (`24h -> +4h`) | **`swinus-ham-edge-14m-4h-v2`** | **`4.4440`** | `INV`: `4.384 / 7.08 mmHg` (beats old `1.5B` by `-0.076`!), `HR=4.77`, `ST=0.028 mV`, `QRS=6.89 ms`, `PTT=23.3 ms` | **`15.9 MB` INT8 (`4.8 ms` CPU)** / **`24.5 MB` Rust-WASM `SWH2`** (`36.6 ms`) |
| `4h` (`24h -> +4h`) | `swinus-chronos3-1.5b-lc24h-4h-v3` | `4.5197` | Long-horizon ICU trend (prior BP-only baseline) | Server GPU |
| `125 Hz` (`12L ECG+PPG+ABP`) | **`swinus-ham-wav14l-14m-edge-v3`** | **`4.1157`** | `ICU_ALL`: `abpMAE=7.89`, `II_r2s=0.544`, `ppg_r=0.682`; `12L`: `r2s=0.424`, `1L->12L=0.352`, `2L->12L=0.370` (`Einth=0.0075 mV`) | **`14.1 MB` INT8 (`11.3 ms` CPU)** / **`18.2 MB` Rust-WASM `SWW3`** (`4.9e-5` parity) |
| `125 Hz` (`12L ECG+PPG+ABP`) | `swinus-ham-wav14l-55m-v3` | `4.2033` | `ICU_ALL`: `abpMAE=7.90`, `II_r2s=0.544`; `12L`: `r2s=0.423`, `1L->12L=0.351` (`Einth=0.0069 mV`) | Teacher waveform model (`48.9M`) |
| `125 Hz` (`ECG+PPG -> BP`) | `swinus-jepa-ptt-v3-55m` | — | `5.57 mmHg` cuffless MAP MAE (`+40.8%` skill) | Waveform encoder |

---

## Repository Structure

```text
swinus-rhythms/
├── src/swinus_rhythms/
│   ├── schema.py                  # Canonical 16-ch / 24-ch HAM & 12-lead ECG schemas & scales
│   ├── splits.py                  # Patient-level splits & waveform-fingerprint deduplication
│   ├── metrics.py                 # CRPS, quantile pinball, hypotension onset AUROC, Mondrian CQR
│   ├── eval_locked.py             # Locked evaluation gate, CQR calibration, 5 signal-blind controls
│   ├── ingest/                    # Multi-dataset catalog, S3/PhysioNet/VitalDB ingest, 1 Hz ECG+PTT, 12-lead builder
│   ├── models/                    # HAM-Trend, HAM-Wav14L, Forecaster, Edge distillation, JEPA-PTT, ZS baselines
│   └── optim/                     # Cautious NorMuon (Polar Express) & SOAP optimizers
├── swinus_ham_wasm/               # Zero-dependency pure-Rust WebAssembly runtime (Trend + 14-ch Wav14L)
├── scripts/
│   ├── audit_leakage.py           # End-to-end patient/waveform leakage & test-lock auditor
│   ├── export_ham_wasm.py         # PyTorch -> compact FP16 binary exporter for Rust WASM
│   ├── export_ham_space_examples.py # CC BY 4.0 unseen-val clinical example gallery builder
│   ├── check_public_sanitization.py # Automated pre-commit/CI sanitization guard
│   └── slurm/                     # Portable anonymized SLURM HPC job templates
├── runs_metrics/                  # Sanitized validation metrics & CQR calibration JSON receipts
└── tests/                         # Core unit tests (causality, splits, scaling, optimizers, models)
```

---

## Quickstart

### Install & Run Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[forecast,ingest,edge]"

PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Build & Verify the Pure-Rust WebAssembly Runtime

```bash
cd swinus_ham_wasm
cargo test --release
wasm-pack build --target web --release
```

### Run on Any SLURM HPC Cluster

See [`scripts/slurm/README.md`](scripts/slurm/README.md) for portable SLURM templates:

```bash
cp scripts/slurm/env.sh.example scripts/slurm/env.local.sh
# Edit scripts/slurm/env.local.sh with your workspace paths
mkdir -p logs
```

### Pre-Push Sanitization Check

```bash
python3 scripts/check_public_sanitization.py
```

---

## Datasets & Licensing

`Swinus Rhythms` ingests open physiological databases via their official public repositories (including `VitalDB`, `Barcelona SICU`, `PTB-XL`, `MIMIC-III`, `MIMIC-IV`, `MIMIC-IV-ECG`, `MGH/MF`, `Autonomic Aging`, `AURICLE`, `CHARIS`, `INCART`, `PTB`, `Erlangen Radar/TFM`, `SLPDB`, `PRCP`, `Cerebral Vasoregulation`, and `Bio-Z BP`). Raw patient waveforms are never committed to this repository. Browser/demo example curation (`scripts/export_ham_space_examples.py`) restricts output strictly to permissively licensed (`CC BY 4.0`) unseen validation records with full DOI provenance.

## Clinical Disclaimer

This software and its models are provided for **research purposes only** and are not cleared or approved as a medical device for clinical diagnosis or treatment decisions.
