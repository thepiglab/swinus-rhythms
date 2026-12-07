# `swinus_ham_wasm`

Pure-Rust, zero-ML-runtime WebAssembly inference engine (`230 KB` `.wasm`) for **`Swinus Rhythms HAM`** (`Hemodynamic & Autonomic Multimodal`):

1. **`HamTrendEngine` (`SWH2` FP16 format)** — exact pure-Rust port of `SwinusHAMEdgeModel` (`src/swinus_rhythms/models/swinus_ham_trend.py`):
   - **Inputs**: Any subset of 24 causal channels (`MAP/SBP/DBP/HR/SpO2/RESP/EtCO2/Temp/CVP/NIBP/dPdt/PPV/PPG_amp` + 8 causal 1 Hz ECG/PTT features) + 5-bit modality vector `[has_abp, has_cuff, has_ecg, has_ppg, has_resp_spo2]`.
   - **Outputs**: Strictly non-crossing 21-quantile `MAP`, coherent `SBP > MAP > DBP`, 7-quantile `HR`, 7-quantile ECG electrophysiology (`ECG_ST_MV`, `ECG_QRS_MS`, `ECG_RMSSD`, `ECG_PPG_PTT_MS`), and 9 CDF-anchored clinical alerts (`Hypo <65/<60 × 3`, `Tachy >110`, `Brady <50`, `Acute ST Shift >= 0.10 mV`).
2. **`HamWav14LEngine` (`SWW2` FP16 format)** — exact pure-Rust port of `SwinusHAMWav14LModel` v2 (`src/swinus_rhythms/models/swinus_ham_wav.py`):
   - **Inputs**: 125 Hz canonical 14-channel cardiac space (`12-Lead ECG [I, II, III, aVR, aVL, aVF, V1..V6] + PPG + ABP`, any 1/2/6/12-lead or modality subset, right-aligned `6s..24s` context) + 7 slow 1 Hz bedside covariates.
   - **Outputs**: Non-crossing `(q10, q50, q90)` future waveforms across all 14 channels (trained with Einthoven & Goldberger physics consistency) + per-second coherent `MAP/SBP/DBP/HR`.

## Build & Verify PyTorch Parity
```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --offline --release -- --nocapture
wasm-pack build --target web --release --no-opt -- --offline
```
