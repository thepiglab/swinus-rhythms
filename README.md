# Swinus Rhythms

**General Human Hemodynamic & Cardiac Multimodal Forecasting (`swinus-*` / `HAM`)**

`Swinus Rhythms` is a single-model clinical physiological forecasting framework designed for real-world patient monitoring across intensive care, operating room, and ambulatory settings. It combines multi-horizon **24-channel any-subset vital + ECG electrophysiology forecasting** (`10s / 1m / 4h`) with **14-channel 125 Hz 12-lead ECG + PPG + invasive ABP waveform forecasting**, strict zero-leakage patient-level validation, conformal uncertainty calibration, and a zero-dependency **pure-Rust WebAssembly** browser runtime.

---

## Key Capabilities

### 1. HAM, HAM-v2 & HAM-v3 — Hemodynamic & Autonomic Multimodal Forecasters
- **Known-Future Actuator & Rolling Phase-Aligned Forecaster (`swinus_ham_v3.py` + `swinus_ark_fox.py` — `HAM-v3`):**
  - Adds a strictly zero-leakage **12-channel clinician-controlled planned actuator branch (`HAMv3FutureCtrlNet`)** (propofol/remifentanil rates & target concentrations, MAC, inspired anesthetic, vasopressor, vasodilator, rocuronium, PEEP, set TV, set FiO2 — strictly excluding all patient response variables) with causal dilated onset convolution (`d = 1, 3, 9`) and zero-init residual gating (bit-exact `HAM-v2` warm-start when no future plan is supplied).
  - Trains with **Paired Rolling-Origin Phase-Alignment & Anti-Echo Loss**, directly aligning rolling forecast velocity at lag 0 while suppressing stale persistence echoes at turning points.
  - Supports three edge sequence mixers via `--edge-mixer {standard,fox,ark}`:
    - **`FoX` (`FoXTransformerBlock`):** per-head `QK-RMSNorm` + learned data-dependent scalar forget gate $f_t \in (0, 1)$ + `SwiGLU`, flushing stale pre-induction baselines on regime shifts. Distilled `FoX` (`7.1M`, `swinus-ham-v3-fox-edge-14m-10s-dist`) beats its `209M` teacher on both past-only (`3.755` vs `3.762`) and planned CRPS (**`3.611`**, all-time `10s` record!). On **80 unseen OR surgeries (`--cohort or_drugs`)**, planned clinician actuators boost `+15m` anticipatory correlation **`+43.3%`** (`0.334 -> 0.478`), directional accuracy to **`85.2%`**, amplitude to **`0.689×`**, cut velocity echo another **`-35.3%`** (`0.237 -> 0.153`), and achieve **sub-7-minute median timing**: `q50` nadir MAE **`6.89m`**, `c65` crossing MAE **`6.76m`** (`-60.7%` vs `HAM-v2 1.5B`'s `17.2m`), and `nadH` **`5.98m`**!
    - **`Ark` (`ArkRoutedAttentionBlock`, `arXiv:2612.06276`):** causal per-KV-group router folding **`85–86%`** of steady-state history into a log-space decayed `1 + elu` linear recurrent state while retaining **`14–15%`** in exact exponential KV cache (`4.77e-7` parity vs $O(1)$-per-tick streaming `step()`). At longer **`24h` circadian context (`1m`, `120` patches, full `12,716`-stay store)**, distilled `Ark` (`6.8M`, `13.9%` KV) **outperforms full-softmax `FoX` on every metric** (`PAST_COMP 3.7475 < 3.7521`, `INV_PLANNED 3.5351 < 3.5367`, `CUFF 4.0192 < 4.0276`, `r_antic 0.239 > 0.209`) while **autonomously retaining `3.311×` (`1m`) / `2.453×` (`10s`) / `1.518×` (`4h`) more high-shock & drug-bolus patches** in exact softmax KV cache with zero event labels. On `10s`, distilled `Ark` beats `1.5B` `HAM-v3` on `INV_PLANNED` (`3.872` vs `3.934`) and reaches **`+15m MAE = 7.62 mmHg`**, **`r_antic = 0.484`**, **`dir8 = 85.7%`**, **`velEcho = 0.149`**, and **`nadH = 5.97m`** on 80 unseen OR surgeries.
- **44-Channel Causal Zero-Lag Trend Forecaster (`swinus_ham_v2.py` — `HAM-v2`):**
  - Extends `HAM` with **20 causal clinical intervention & physiological driver tracks** (`DRUG_PROPOFOL_{RATE,CT}`, `DRUG_REMI_{RATE,CT}`, `ANES_{MAC,INSP_AGENT,EXP_AGENT}`, `DRUG_{VASOPRESSOR,VASODILATOR,ROC_RATE}`, `BIS`, `BIS_SR`, `VENT_{PEEP,PIP,TV,FIO2}`, `CO_LMIN`, `SVV_PCT`, `PLETH_PERF_INDEX`, `ICP_MEAN`), a **strictly causal 5-tick trimmed-mean arterial flush despiker**, and an **on-the-fly 16-channel physiological/pharmacodynamic precursor bank** (`44 -> 60` channels).
  - Replaces the flat dense output head with **`HAMv2HorizonDecoder`** (`K_h = 16` learned horizon cross-attention tokens), directly outputting calibrated `map_q21`, coherent `SBP > MAP > DBP`, `hr_q7`, `ecg_q7`, **minute-by-minute `hypo65_step_logits`**, **exact time-to-nadir `nadir_logits`**, **`K = 8` coherent curved trajectories (`traj_k8`)** trained with a proper multivariate level+velocity Energy Score, and 9 CDF+hazard-anchored clinical alerts.
  - **Quantitatively verified on identical unseen `val` stays (`scripts/audit_forecast_lag.py`):** increases new-onset hypotension `< 65 mmHg` median-crossing detection by **9×–26×** (`10s: 4.9% -> 68.4%`, `1m: 6.5% -> 60.1%`, `4h: 3.0% -> 77.8%`), cuts nadir timing MAE by **`-33%` to `-37%`** (`10s: 11.01m -> 7.41m`, `1m: 22.37m -> 14.14m`, `4h: 91.92m -> 59.79m`), doubles move amplitude (`0.24x -> 0.45–0.56x`), and restores realistic trajectory curvature (`0.85–1.02x` of true patient dynamics).
- **Any-Subset 24-Channel Multi-Horizon Trend Model (`swinus_ham_trend.py` — `HAM-v1`):**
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
  - Compiles **`HamV2Engine` (`SWH3`, 44-ch causal zero-lag + despiker + 16-ch precursor bank + `traj_k8`)**, `HamTrendEngine` (`SWH2`, 24-ch any-subset), and `HamWav14LEngine` (`SWW2` / `SWW3`, 14-ch 125 Hz 12-lead ECG + PPG + ABP with sub-sample beat-phase prior) into a single **~354 KB `.wasm` binary** with **zero external ML runtime dependencies** (no ONNX Runtime, no PyTorch, no WebGPU required).
  - FP16 binary weight exporter (`scripts/export_ham_wasm.py`) with automated PyTorch-vs-Rust parity tests (`swinus_ham_wasm/tests/parity.rs`) verified across trained models:
    - **`HAM-v2` (`SWH3`):** `swinus-ham-v2-edge-14m-10s` (`11.2 MB`, **`1.7e-4`** max abs error, `39.9 ms`), `swinus-ham-v2-edge-14m-1m-v2` (`11.1 MB`, **`1.3e-4`**, `37.5 ms`), `swinus-ham-v2-edge-14m-4h-v2` (`11.2 MB`, **`5.8e-4`**, `40.2 ms`).
    - **`HAM-v1` & Waveform (`SWH2` / `SWW3`):** `swinus-ham-wav14l-14m-edge-v3` (`18.2 MB` `SWW3`, **`4.9e-5`**, `111 ms`), `swinus-ham-edge-14m-1m-v2` (`13.8 MB` `SWH2`, **`5.5e-4`**, `35.5 ms`), `swinus-ham-edge-14m-4h-v2` (`24.5 MB` `SWH2`, **`5.8e-4`**, `36.6 ms`), and `swinus-ham-edge-14m-10s` (`20.9 MB` `SWH2`, **`6.7e-4`**, `24.8 ms`).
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

Selected single-model validation checkpoints from `runs_metrics/` (composite hemodynamic score `COMP` combining invasive & cuff-anchored CRPS; lower is better; all canonical `HAM-v2` runs use 44-channel `unified_v4_causal` with identical `origin_ctx_len=360`):

| Cadence / Task | Model (Single Model, No Ensembles) | Val `COMP` | Invasive `MAP` CRPS / Timing / Causal Lift / Multimodal Targets | Deployment Footprint |
|---|---|---:|---:|---|
| `10s` (`4h -> +30m`) | **`swinus-ham-v2-1.5b-10s`** (`HAM-v2`) | **`3.8816`** | `INV_C`: `3.700` (`< VITALS 3.730`, **`r_antic 0.295/0.310` `+9.7%`**), `CUFF=4.155`, `dir8=78.4%`, `curv=1.04x`, `nadT=7.56m` | 44-ch HAM-v2 Server (`1.5B` DoRA) |
| `10s` (`4h -> +30m`) | **`swinus-ham-v3-fox-edge-14m-10s-dist`** (`HAM-v3 FoX`) | **`4.0085`** | `INV_PAST`: **`3.755`** (beats `209M`!), **`INV_PLANNED`: `3.611`** (**ALL-TIME `10s`!** `OR q50 nad=6.89m, c65=6.76m, rA=0.478, d8=85.2%`) | **`FoX` Edge (`7.1M`, KD from `209M`)** |
| `10s` (`4h -> +30m`) | **`swinus-ham-v3-209m-10s`** (`HAM-v3`) | **`3.9921`** | `INV_PAST`: `3.762`, **`INV_PLANNED`: `3.636`** (`r_antic 0.342/0.392`, `dir8=80.3%`, `nadT=6.99m`, `curv=0.97x`) | **Apache-2.0** `HAM-v3` (`212M`) |
| `10s` (`4h -> +30m`) | **`swinus-ham-v3-edge-14m-10s`** (`HAM-v3`) | **`4.0097`** | `INV_PAST`: `3.783`, **`INV_PLANNED`: `3.646`** (`q50 nadT=7.41m`, `c65=7.89m`, `contr=7.4%`, `curv=0.91x`) | **`11.3 MB`** `HAM-v3` Edge (`5.5M`) |
| `10s` (`4h -> +30m`) | **`swinus-ham-v3-ark-edge-14m-10s`** (`HAM-v3 Ark`) | `4.1072`\* | `INV_PAST`: `3.795`, **`INV_PLANNED`: `3.638`** (`q50 nadT=7.47m`, **`nadH=7.32m`**, **`14%` KV / `1.41×` event salience**) | **`Ark` Streaming Edge (`6.8M`)** (\*pre-KD) |
| `10s` (`4h -> +30m`) | **`swinus-ham-v3-fox-edge-14m-10s`** (`HAM-v3 FoX`) | `4.1073`\* | `INV_PAST`: `3.791`, **`INV_PLANNED`: `3.634`** (`dir8=80.7%`, **`OR nadH=5.90m, rA=0.463, d8=84.9%`**) | **`FoX` Edge (`7.1M`)** (\*pre-KD) |
| `10s` (`4h -> +30m`) | **`swinus-ham-v2-edge-12m-10s`** (`HAM-v2`) | **`3.9830`** | `INV_C`: `3.751` (`< VITALS 3.788`), `CUFF=4.331`, `dir8=78.0%`, `c65T=6.76m` (KD from `1.5b-10s`) | **`27 MB` Rust-WASM `SWH3`** (`12M` Edge) |
| `10s` (`4h -> +30m`) | **`swinus-ham-v2-edge-14m-10s`** (`HAM-v2`) | **`3.9847`** | `INV_C`: `3.764` (`< VITALS 3.807`, **`r_antic +14.8%`**), `CUFF=4.316`, `nadT=7.41m`, `c65T=6.85m`, `dir8=77.6%` | **`11.2 MB` Rust-WASM `SWH3`** (`1.7e-4` parity, `39.9 ms` CPU) |
| `10s` (`4h -> +30m`) | `swinus-ham-v2-209m-10s` (`HAM-v2`) | `3.9997` | `INV_C`: `3.773` (`< VITALS 3.793`, `r_antic +7.0%`), `CUFF=4.340`, `dir8=80.3%`, `nadH=7.41m`, `curv=1.10x` | **Apache-2.0** 44-ch HAM-v2 (`211M`) |
| `10s` (`4h -> +30m`) | `swinus-ham-trend-1.5b-10s-v2` (`HAM-v1`) | `4.4220` | `INV`: `4.226` (`< NO_ECG 4.247`), `CUFF+ECG=4.717` (canonical `octx=360`) | 24-ch HAM-v1 (`1.5B` DoRA) |
| `1m` (`24h -> +1h`) | **`swinus-ham-v2-209m-1m-lc24h`** (`HAM-v2`) | **`3.4782`** | `INV_C`: `3.379`, `CUFF=3.627`, `dir8=76.2%`, `nadT=14.23m`, `curv=0.97x` (full `24h` circadian ctx) | **Apache-2.0** 44-ch HAM-v2 (`211M`) |
| `1m` (`12h -> +1h`) | `swinus-ham-v2-209m-1m` (`HAM-v2`) | `3.4949` | `INV_C`: `3.392`, `CUFF=3.650`, `dir8=80.1%`, `nadH=14.16m`, `curv=1.05x` | **Apache-2.0** 44-ch HAM-v2 (`211M`) |
| `1m` (`12h -> +1h`) | `swinus-ham-v2-1.5b-1m` (`HAM-v2`) | `3.5311` | `INV_C`: `3.448`, `CUFF=3.655`, `dir8=76.5%`, `nadT=14.24m`, `curv=0.93x` | 44-ch HAM-v2 Server (`1.5B` DoRA) |
| `1m` (`12h -> +1h`) | **`swinus-ham-v2-edge-14m-1m-v2`** (`HAM-v2`) | **`3.5792`** | `INV_C`: `3.465`, `CUFF=3.750`, `dir8=74.5%`, `nadT=14.11m`, `curv=0.78x` (KD from `lc24h`) | **`11.1 MB` Rust-WASM `SWH3`** (`1.3e-4` parity, `37.5 ms` CPU) |
| `1m` (`24h -> +1h`) | `swinus-ham-trend-209m-1m-cos1k` (`HAM-v1`) | `3.5345` | `INV`: `3.405 / 5.39 mmHg` (`cov90=0.908`), `HR=3.23`, `ST=0.024 mV`, `PTT=20.6 ms` | **Apache-2.0** 24-ch HAM-v1 (`211M`) |
| `4h` (`12h -> +4h`) | **`swinus-ham-v2-1.5b-4h`** (`HAM-v2`) | **`4.3064`** | `INV_C`: `4.263`, `CUFF=4.371`, `cov90=0.909`, `r_antic=0.223/0.255`, `nadT=59.66m` | 44-ch HAM-v2 Server (`1.5B` DoRA) |
| `4h` (`12h -> +4h`) | **`swinus-ham-v2-209m-4h`** (`HAM-v2`) | **`4.3082`** | `INV_C`: `4.253`, `CUFF=4.391`, `dir8=81.6%` (`+60m`), **`nadT=59.45m`** (`-35%` vs `v1`) | **Apache-2.0** 44-ch HAM-v2 (`211M`) |
| `4h` (`12h -> +4h`) | **`swinus-ham-v3-fox-edge-14m-4h-dist`** (`HAM-v3 FoX`) | **`4.3238`** | `INV_C`: `4.287`, **`CUFF=4.379`** (beats `209M` `HAM-v3` `4.3311` & all `HAM-v2` edge models!) | **`FoX` Edge (`7.1M`, KD from `209M`)** |
| `4h` (`12h -> +4h`) | **`swinus-ham-v3-ark-edge-14m-4h-dist`** (`HAM-v3 Ark`) | **`4.3341`** | `INV_C`: `4.287`, `CUFF=4.405`, **`14.3%` KV / `1.52×` autonomous event salience** | **`Ark` Streaming Edge (`6.8M`)** |
| `4h` (`12h -> +4h`) | **`swinus-ham-v2-edge-14m-4h-v2`** (`HAM-v2`) | **`4.3266`** | `INV_C`: `4.261`, `CUFF=4.425`, `cov90=0.910`, `dir8=77.8%`, `nadT=59.62m` (KD from `1.5b-4h`) | **`11.2 MB` Rust-WASM `SWH3`** (`5.8e-4` parity, `40.2 ms` CPU) |
| `4h` (`24h -> +4h`) | `swinus-ham-trend-209m-4h-cos900` (`HAM-v1`) | `4.3817` | `INV`: `4.290 / 6.99 mmHg` (`cov90=0.894`, beats `NO_ECG 4.312`), `HR=4.65`, `PTT=21.0 ms` | **Apache-2.0** 24-ch HAM-v1 (`211M`) |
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
