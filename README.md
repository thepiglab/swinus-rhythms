# Swinus Rhythms

**General Human Hemodynamic & Cardiac Multimodal Forecasting (`swinus-*` / `HAM`)**

`Swinus Rhythms` is a single-model clinical physiological forecasting framework designed for real-world patient monitoring across intensive care, operating room, and ambulatory settings. It combines multi-horizon **44-channel causal any-subset vital + ECG electrophysiology + clinical intervention forecasting** (`10s / 1m / 4h`) with **14-channel 125 Hz 12-lead ECG + PPG + invasive ABP waveform forecasting**, strict zero-leakage patient-level validation, conformal uncertainty calibration, and a zero-dependency **pure-Rust WebAssembly** browser runtime.

---

## Key Capabilities

### 1. HAM, HAM-v2 & HAM-v3 — Hemodynamic & Autonomic Multimodal Forecasters
- **Known-Future Actuator, Phase-Aligned & Compact-Mixer Forecaster (`swinus_ham_v3.py` + `swinus_ark_fox.py` — `HAM-v3`):**
  - Adds a strictly zero-leakage **12-channel clinician-controlled planned actuator branch (`HAMv3FutureCtrlNet`)** (propofol/remifentanil rates & target concentrations, MAC, inspired anesthetic, vasopressor, vasodilator, rocuronium, PEEP, set TV, set FiO2 — strictly excluding all patient response variables) with causal dilated onset convolution (`d = 1, 3, 9`) and zero-init residual gating (bit-exact `HAM-v2` warm-start when no future plan is supplied).
  - Trains with **Paired Rolling-Origin Phase-Alignment & Anti-Echo Loss** (`phase_w=0.25`), balanced **`65%` past-only / `35%` planned** supervision (closing the past-only CRPS gap vs `HAM-v2`), `L2-SP` pretrained-prior anchoring, and low-rank **Pure-DoRA (`r=16`, attention-only)** adaptation for long-horizon (`1m`/`4h`) foundation models to prevent overfitting on smaller `20k–29k`-origin cohorts.
  - Supports compact sequence mixers via `--edge-mixer {standard,fox,fox_plus,fox_plus_loop,ark,ark_mha,fox_moe}`:
    - **`FoX` (`FoXTransformerBlock`):** per-head `QK-RMSNorm` + learned data-dependent scalar forget gate $f_t \in (0, 1)$ + `SwiGLU`, flushing stale pre-induction baselines on regime shifts. Clean distilled **`Dense FoX`** is the #1 compact `HAM-v3` accuracy architecture across all three cadences (`10s: 4.5156 / PLN 3.9707`, `1m 24h: 3.7344 / PLN 3.5277`, `4h 24h: 4.6871`).
    - **`Ark` / `Ark-MHA` (`ArkRoutedAttentionBlock`, `arXiv:2612.06276`):** causal per-head/per-KV-group router folding **`~84–86%`** of steady-state history into a log-space decayed `1 + elu` linear recurrent state while retaining **`~14–16%`** in exact exponential KV cache (`4.77e-7` parity vs $O(1)$-per-tick streaming `step()`). At `24h` `1m` context, distilled **`Ark-MHA`** (`3.7492`) matches full-KV `Dense FoX` (`3.7390`) within `0.010` using **6.3× less KV cache (`15.9%`)** while autonomously retaining **`2.075×`** more high-shock & drug-bolus patches than steady-state patches with zero event labels.
    - **`FoX-MoE` (`SparseSwiGLUMoE`, top-2 of 8 experts) & `FoX+ Loop` (`DepthAttnResidual` + 2× shared-weight loop + `k=3` causal short conv):** zero-bias `FoX-MoE` (`aux_w=0.004`) autonomously develops multi-layer specialist experts across all 5 layers (up to **`1.34×`** on ramps, **`1.30×`** on high-frequency spikes, **`1.21×`** on drug boluses, and **`1.13–1.17×`** on steady/ventilator regimes).
- **Zero-Sinkhole Smoothness Architecture & Automated Export Gate (`swinus_ham_v2.py`, `swinus_ham_v3.py`, `scripts/export_ham_wasm.py`):**
  - Eliminates fixed-index horizon sinkholes at the source via (1) true-nadir-indexed & true-hypotensive-step loss supervision (replacing unconstrained `amin(dim=1)`), (2) detached `event_head` summary statistics, (3) a smooth 6-harmonic Fourier + linear `HAMv2HorizonDecoder` step-position basis materialized cleanly into `SWH3`'s exact `hor_dec.step_pos` slot, and (4) a hinged foundation-model patch-seam kink guard (`> 0.40 mmHg`), slashing pretrained 16-step patch-seam kinks by **`2.4×–4×`** (`0.01–0.72 mmHg` max interior step glitch).
  - Supports **asymmetric long-context distillation (`--teacher-ctx-len 1440` → `ctx_len=720`)** so compact `11 MB` `SWH3` browser models inherit `24h` / `4h` flagship teacher knowledge without changing the `SWH3` WASM binary contract.
- **44-Channel Causal Zero-Lag Trend Forecaster (`swinus_ham_v2.py` — `HAM-v2`):**
  - Extends `HAM` with **20 causal clinical intervention & physiological driver tracks** (`DRUG_PROPOFOL_{RATE,CT}`, `DRUG_REMI_{RATE,CT}`, `ANES_{MAC,INSP_AGENT,EXP_AGENT}`, `DRUG_{VASOPRESSOR,VASODILATOR,ROC_RATE}`, `BIS`, `BIS_SR`, `VENT_{PEEP,PIP,TV,FIO2}`, `CO_LMIN`, `SVV_PCT`, `PLETH_PERF_INDEX`, `ICP_MEAN`), a **strictly causal 5-tick trimmed-mean arterial flush despiker**, and an **on-the-fly 16-channel physiological/pharmacodynamic precursor bank** (`44 -> 60` channels).
  - Replaces the flat dense output head with **`HAMv2HorizonDecoder`** (`K_h = 16` learned horizon cross-attention tokens), directly outputting calibrated `map_q21`, coherent `SBP > MAP > DBP`, `hr_q7`, `ecg_q7`, **minute-by-minute `hypo65_step_logits`**, **exact time-to-nadir `nadir_logits`**, **`K = 8` coherent curved trajectories (`traj_k8`)** trained with a proper multivariate level+velocity Energy Score, and 9 CDF+hazard-anchored clinical alerts.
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
  - FP16 binary weight exporter (`scripts/export_ham_wasm.py`) with automated **No-Sinkhole Smoothness Gate** and PyTorch-vs-Rust parity tests (`swinus_ham_wasm/tests/parity.rs`) verified across clean trained champions:
    - **`HAM-v2` (`SWH3`, zero-sinkhole):** `10s` (`11.19 MB`, **`1.53e-4`** max abs error, `38.6 ms`, glitch `0.059 mmHg`), `1m` (`11.13 MB`, **`1.07e-4`**, `38.0 ms`, glitch `0.071 mmHg`), `4h` (`11.22 MB`, **`2.90e-4`**, `40.8 ms`, glitch `0.013 mmHg`).
    - **`HAM-v1` & Waveform (`SWH2` / `SWW3`):** `swinus-ham-wav14l-14m-edge-v3` (`18.2 MB` `SWW3`, **`4.90e-5`**, `111.0 ms`), `swinus-ham-edge-14m-1m-v2` (`13.8 MB` `SWH2`, **`5.5e-4`**, `35.5 ms`), `swinus-ham-edge-14m-4h-v2` (`24.5 MB` `SWH2`, **`5.8e-4`**, `36.6 ms`), and `swinus-ham-edge-14m-10s` (`20.9 MB` `SWH2`, **`6.7e-4`**, `24.8 ms`).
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

Clean zero-sinkhole single-model validation champions from `runs_metrics/` evaluated on the full 12,716-stay 44-channel `unified_v4_causal_full` cohort (composite hemodynamic score `COMP = 0.60 * INV_PAST + 0.40 * CUFF`; lower is better; all runs use identical canonical `origin_ctx_len=360` and pass the automated No-Sinkhole Smoothness Gate):

| Cadence / Task | Model (Single Model, No Ensembles) | Val `COMP` | Key `val` Metrics (`INV`, `PLN`, `CUFF`, `r_antic`, `glitch`) | Deployment Footprint |
|---|---|---:|---|---|
| **`10s` (`4h -> +30m`)** | **`swinus-ham-v3-1p5b-10s-flagship`** (`HAM-v3` DoRA) | **`4.3209`** | `INV 4.1182`, **`PLN 3.9152`** (`rA 0.380/0.438`, `d8 81.6%`), **`CUFF 4.6249`**, `curv 0.96×`, `glitch 0.72` | 44-ch `HAM-v3` Flagship (`1.5B` DoRA) |
| `10s` (`2h -> +30m`) | **`swinus-ham-v2-edge-14m-10s-clean-dist`** (`HAM-v2`) | **`4.4480`** | `INV 4.2059`, `CUFF 4.8112`, `cov90 0.913`, `rA 0.235/0.258`, **`glitch 0.059`** | **`11.19 MB` Rust-WASM `SWH3`** (`1.53e-4` parity, `38.6 ms`) |
| `10s` (`4h -> +30m`) | `swinus-ham-v3-209m-10s-curr` (`HAM-v3` 2-stage) | `4.4698` | `INV 4.1612`, `PLN 3.9602`, `rA 0.261/0.281`, `curv 0.82×`, `glitch 0.70` | **Apache-2.0** `HAM-v3` (`212M`) |
| `10s` (`2h -> +30m`) | **`swinus-ham-v3-fox-10s-clean-dist`** (`HAM-v3 FoX`) | `4.5156` | `INV 4.2019`, **`PLN 3.9707`** (`rA 0.340/0.393`, `d8 81.5%`), **`glitch 0.09`** | **`~14 MB` `HAM-v3 Dense FoX`** (`7.0M`) |
| `10s` (`2h -> +30m`) | `swinus-ham-v3-fox-moe8-sharp-10s-clean` (`FoX-MoE`) | `4.5902` | `PLN 4.0101`; autonomous 5-layer specialist routing up to `1.34×` (zero bias) | `HAM-v3` Sparse `FoX-MoE` (`8` experts, top-2) |
| **`1m` (`24h -> +1h`)** | **`swinus-ham-v3-1p5b-1m-r16`** (`HAM-v3` Pure-DoRA `r=16`) | **`3.6053`** | **`INV 3.4495`**, `PLN 3.4481`, **`rA 0.223/0.359`**, **`glitch 0.16`** (`@300 CUFF 3.7877`) | 44-ch `HAM-v3` Flagship (`1.5B` Pure-DoRA `r=16`) |
| `1m` (`24h -> +1h`) | **`swinus-ham-v3-209m-1m-flagship`** (`HAM-v3`) | **`3.6321`** | `INV 3.4821`, `PLN 3.4902`, `CUFF 3.8572`, `rA 0.210/0.343`, `cov90 0.916`, `glitch 0.41` | **Apache-2.0** `HAM-v3` (`212M`) |
| `1m` (`12h -> +1h`) | **`swinus-ham-v2-edge-14m-1m-dist1p5b`** (`HAM-v2`) | **`3.6949`** | `INV 3.5240`, `CUFF 3.9513`, **`cov90 0.901`**, `rA 0.212/0.300`, **`glitch 0.071`** (`24h->12h` KD) | **`11.13 MB` Rust-WASM `SWH3`** (`1.07e-4` parity, `38.0 ms`) |
| `1m` (`24h -> +1h`) | **`swinus-ham-v3-fox-24h-1m-dist1p5b`** (`HAM-v3 FoX`) | **`3.7344`** | `INV 3.5486`, `PLN 3.5277`, all 3 drug counterfactuals right physiological sign, `glitch 0.16` | **`~14 MB` `HAM-v3 Dense FoX 24h`** (`7.0M`) |
| `1m` (`24h -> +1h`) | `swinus-ham-v3-arkmha-24h-1m-dist209m` (`Ark-MHA`) | `3.7492` | `INV 3.5871`, `CUFF 3.9924`, **`15.9%` KV cache** (`2.075×` event-vs-steady KV selectivity), `glitch 0.16` | **`~14 MB` Streaming `Ark-MHA 24h`** (`7.1M`) |
| **`4h` (`24h -> +4h`)** | **`swinus-ham-v3-209m-4h-flagship`** (`HAM-v3`) | **`4.5141`** | **`INV 4.4281`**, `PLN 4.4369`, `CUFF 4.6431`, **`cov90 0.910`**, `rA 0.276/0.242`, `glitch 0.53` | **Apache-2.0** `HAM-v3` (`212M`) |
| `4h` (`24h -> +4h`) | **`swinus-ham-v3-1p5b-4h-r16`** (`HAM-v3` Pure-DoRA `r=16`) | `4.5188` | **`CUFF 4.5904`**, **`rA 0.297/0.250`**, **`dir8 78.1%`**, `glitch 0.44` | 44-ch `HAM-v3` Flagship (`1.5B` Pure-DoRA `r=16`) |
| `4h` (`24h -> +4h`) | **`swinus-ham-v3-fox-24h-4h-dist209m`** (`HAM-v3 FoX`) | **`4.6871`** | `INV 4.5776`, `CUFF 4.8513`, `rA 0.211/0.223`, **`glitch 0.03`** | **`~14 MB` `HAM-v3 Dense FoX 24h`** (`7.0M`) |
| `4h` (`12h -> +4h`) | **`swinus-ham-v2-edge-14m-4h-distv3-cos2400`** (`HAM-v2`) | **`4.7082`** | `INV 4.6201`, `CUFF 4.8404`, `cov90 0.890`, `rA 0.217/0.222`, **`glitch 0.013`** (`24h->12h` KD) | **`11.22 MB` Rust-WASM `SWH3`** (`2.90e-4` parity, `40.8 ms`) |
| **`125 Hz` (`12L ECG+PPG+ABP`)** | **`swinus-ham-wav14l-14m-edge-v3`** (`SWW3`) | **`4.1157`** | `ICU_ALL`: `abpMAE=7.89`, `II_r2s=0.544`, `ppg_r=0.682`; `12L`: `r2s=0.424`, `1L->12L=0.352`, `Einth=0.0075 mV` | **`14.1 MB` INT8 (`11.3 ms`)** / **`18.2 MB` Rust-WASM `SWW3`** (`4.90e-5` parity) |
| `125 Hz` (`12L ECG+PPG+ABP`) | `swinus-ham-wav14l-55m-v3` | `4.2033` | `ICU_ALL`: `abpMAE=7.90`, `II_r2s=0.544`; `12L`: `r2s=0.423`, `1L->12L=0.351` (`Einth=0.0069 mV`) | Teacher waveform model (`48.9M`) |
| `125 Hz` (`ECG+PPG -> BP`) | `swinus-jepa-ptt-v3-55m` | — | `5.57 mmHg` cuffless MAP MAE (`+40.8%` skill) | Waveform SSL encoder |

---

## Repository Structure

```text
swinus-rhythms/
├── src/swinus_rhythms/
│   ├── schema.py                  # Canonical 16-ch / 24-ch HAM & 12-lead ECG schemas & scales
│   ├── splits.py                  # Patient-level splits & waveform-fingerprint deduplication
│   ├── metrics.py                 # CRPS, quantile pinball, hypotension onset AUROC, Mondrian CQR
│   ├── eval_locked.py             # Locked evaluation gate, CQR calibration, 5 signal-blind controls
│   ├── ingest/                    # Multi-dataset catalog, S3/PhysioNet/VitalDB ingest, 1 Hz ECG+PTT, 44-ch causal & 12-lead builders
│   ├── models/                    # HAM-v3, HAM-v2, HAM-v1, Ark/FoX/MoE/Loop mixers, HAM-Wav14L, Edge KD, JEPA-PTT, ZS baselines
│   └── optim/                     # Cautious NorMuon (Polar Express + L2-SP) & SOAP optimizers
├── swinus_ham_wasm/               # Zero-dependency pure-Rust WebAssembly runtime (SWH2, SWH3, SWW2, SWW3)
├── scripts/
│   ├── audit_leakage.py           # End-to-end patient/waveform leakage & test-lock auditor
│   ├── audit_forecast_lag.py      # Lag, nadir-timing, curvature, step-glitch & OR-cohort clinical auditor
│   ├── export_ham_wasm.py         # PyTorch -> FP16 binary exporter + automated No-Sinkhole Smoothness Gate
│   ├── export_ham_space_examples.py    # CC BY 4.0 unseen-val 24-ch & 125 Hz 12-lead example builder
│   ├── export_ham_v2_space_examples.py # CC BY 4.0 unseen-val 44-ch causal intervention example builder
│   ├── check_public_sanitization.py # Automated pre-commit/CI sanitization guard
│   └── slurm/                     # Portable anonymized SLURM HPC job templates
├── runs_metrics/                  # Sanitized validation metrics, lag audits, split manifests & CQR calibration JSONs
└── tests/                         # Core unit tests (causality, no-sinkhole gradients, Ark/FoX mixers, splits, optimizers)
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
