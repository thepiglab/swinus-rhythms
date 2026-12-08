# `swinus_ham_wasm`

Pure-Rust, zero-ML-runtime WebAssembly inference engine (`~288 KB` `.wasm`) for **`Swinus Rhythms HAM`** (`Hemodynamic & Autonomic Multimodal`):

1. **`HamTrendEngine` (`SWH2` FP16 format)** — exact pure-Rust port of `SwinusHAMEdgeModel` (`src/swinus_rhythms/models/swinus_ham_trend.py`):
   - **Inputs**: Any subset of 24 causal channels (`MAP/SBP/DBP/HR/SpO2/RESP/EtCO2/Temp/CVP/NIBP/dPdt/PPV/PPG_amp` + 8 causal 1 Hz ECG/PTT features) + 5-bit modality vector `[has_abp, has_cuff, has_ecg, has_ppg, has_resp_spo2]`.
   - **Outputs**: Strictly non-crossing 21-quantile `MAP`, coherent `SBP > MAP > DBP`, 7-quantile `HR`, 7-quantile ECG electrophysiology (`ECG_ST_MV`, `ECG_QRS_MS`, `ECG_RMSSD`, `ECG_PPG_PTT_MS`), and 9 CDF-anchored clinical alerts (`Hypo <65/<60 × 3`, `Tachy >110`, `Brady <50`, `Acute ST Shift >= 0.10 mV`).
2. **`HamWav14LEngine` (`SWW2` / `SWW3` FP16 formats)** — exact pure-Rust port of `SwinusHAMWav14LModel` v2/v3 (`src/swinus_rhythms/models/swinus_ham_wav.py`):
   - **Inputs**: 125 Hz canonical 14-channel cardiac space (`12-Lead ECG [I, II, III, aVR, aVL, aVF, V1..V6] + PPG + ABP`, any 1/2/6/12-lead or modality subset, right-aligned `6s..24s` context) + 7 slow 1 Hz bedside covariates.
   - **Causal Beat-Phase Prior**: `SWW2` uses strictly causal integer-lag autocorrelation; `SWW3` upgrades to per-channel mean-centered QRS-derivative autocorrelation, parabolic sub-sample RR interpolation (`±0.4 ms`), fractional 2-beat resampling, and 4 causal cardiac-cycle Fourier phase harmonics.
   - **Outputs**: Non-crossing `(q10, q50, q90)` future waveforms across all 14 channels (trained with Einthoven & Goldberger physics consistency) + per-second coherent `MAP/SBP/DBP/HR`.
   - **Verified Real-Weight Parity** (PyTorch FP16 vs pure Rust, single-thread CPU):
     - `swinus-ham-edge-14m-10s.bin` (`20.91 MB` `SWH2`): `10,449` outputs, **`max_abs_diff = 0.000671`** (`2.6 ppm`), `26.6 ms` load / **`24.8 ms`** infer
     - `swinus-ham-edge-14m-1m-v2.bin` (`13.77 MB` `SWH2`): `3,489` outputs, **`max_abs_diff = 0.000549`** (`1.2 ppm`), `18.2 ms` load / **`35.5 ms`** infer
     - `swinus-ham-edge-14m-4h-v2.bin` (`24.50 MB` `SWH2`): `13,929` outputs, **`max_abs_diff = 0.000580`** (`1.6 ppm`), `31.4 ms` load / **`36.6 ms`** infer
     - `swinus-ham-wav14l-14m-edge-v3.bin` (`18.17 MB` `SWW3`): `31,548` outputs, **`max_abs_diff = 0.000049`**, `32.2 ms` load / **`110.6 ms`** infer

## Build & Verify PyTorch Parity
```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --offline --release -- --nocapture
wasm-pack build --target web --release --no-opt -- --offline
```
