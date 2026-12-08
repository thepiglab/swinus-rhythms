//! Browser WebAssembly bindings for `Swinus Rhythms HAM`:
//!   - `HamTrendEngine`: 24-ch Any-Subset Multi-Horizon `BP + HR + ECG [ST/QRS/RMSSD/PTT]` + 9 Clinical Alerts (`SWH2`)
//!   - `HamV2Engine`: 44-ch Causal Intervention + Precursor Zero-Lag Forecaster + `hypo65_step` + `nadir` + `traj_k8` (`SWH3`)
//!   - `HamWav14LEngine`: 14-ch 125 Hz Universal `12-Lead ECG [I..V6] + PPG + ABP` Waveform Forecaster (`SWW2`/`SWW3`)

pub mod ham_trend;
pub mod ham_v2;
pub mod ham_wav14l;
pub mod ops;

use wasm_bindgen::prelude::*;

use ham_trend::{HamTrendModel, N_HAM_CH};
use ham_v2::{HamV2Model, N_HAM44_CH};
use ham_wav14l::{HamWav14Model, N_WAV_CH};

#[wasm_bindgen]
pub struct HamTrendEngine {
    inner: HamTrendModel,
}

#[wasm_bindgen]
impl HamTrendEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(weights: &[u8]) -> Result<HamTrendEngine, JsError> {
        HamTrendModel::from_bytes(weights)
            .map(|inner| HamTrendEngine { inner })
            .map_err(|e| JsError::new(&e))
    }

    /// Run `SwinusHAMEdgeModel` directly on pre-assembled tensors:
    /// `x24 [24 * L]`, `mod_vec [5]`, `anchors8 [8]`, `mode_cuff`, `dt_cuff`.
    /// Returns flat `[map_q21 (H*21), sbp_med (H), dbp_med (H), hr_q7 (H*7), ecg_q7 (H*28), event_logits (9)]`.
    pub fn forward_tensors(
        &self,
        x24: &[f32],
        mod_vec: &[f32],
        anchors8: &[f32],
        mode_cuff: f32,
        dt_cuff: f32,
    ) -> Result<Vec<f32>, JsError> {
        if x24.len() != N_HAM_CH * self.inner.cfg.ctx_len {
            return Err(JsError::new("x24 length mismatch"));
        }
        if mod_vec.len() != 5 || anchors8.len() != 8 {
            return Err(JsError::new("mod_vec (5) or anchors8 (8) length mismatch"));
        }
        let mv: [f32; 5] = mod_vec.try_into().unwrap();
        let a8: [f32; 8] = anchors8.try_into().unwrap();
        let o = self.inner.forward(x24, &mv, &a8, mode_cuff, dt_cuff);
        let mut flat = Vec::with_capacity(
            o.map_q21.len() + o.sbp_med.len() + o.dbp_med.len() + o.hr_q7.len() + o.ecg_q7.len() + 9,
        );
        flat.extend_from_slice(&o.map_q21);
        flat.extend_from_slice(&o.sbp_med);
        flat.extend_from_slice(&o.dbp_med);
        flat.extend_from_slice(&o.hr_q7);
        flat.extend_from_slice(&o.ecg_q7);
        flat.extend_from_slice(&o.event_logits);
        Ok(flat)
    }
}

#[wasm_bindgen]
pub struct HamV2Engine {
    inner: HamV2Model,
}

#[wasm_bindgen]
impl HamV2Engine {
    #[wasm_bindgen(constructor)]
    pub fn new(weights: &[u8]) -> Result<HamV2Engine, JsError> {
        HamV2Model::from_bytes(weights)
            .map(|inner| HamV2Engine { inner })
            .map_err(|e| JsError::new(&e))
    }

    /// Run `SwinusHAMv2Edge` (`SWH3`) on pre-assembled 44-channel tensors:
    /// `x44 [44 * L]`, `mod_vec6 [6]`, `anchors8 [8]`, `mode_cuff`, `dt_cuff`.
    /// Returns flat `[map_q21 (H*21), sbp_med (H), dbp_med (H), hr_q7 (H*7), ecg_q7 (H*28),
    ///   event_logits (9), hypo65_step_logits (H), nadir_logits (H), traj_k8 (8*H)]`.
    pub fn forward_tensors(
        &self,
        x44: &[f32],
        mod_vec6: &[f32],
        anchors8: &[f32],
        mode_cuff: f32,
        dt_cuff: f32,
    ) -> Result<Vec<f32>, JsError> {
        if x44.len() != N_HAM44_CH * self.inner.cfg.ctx_len {
            return Err(JsError::new("x44 length mismatch"));
        }
        if mod_vec6.len() != 6 || anchors8.len() != 8 {
            return Err(JsError::new("mod_vec6 (6) or anchors8 (8) length mismatch"));
        }
        let mv: [f32; 6] = mod_vec6.try_into().unwrap();
        let a8: [f32; 8] = anchors8.try_into().unwrap();
        let o = self.inner.forward(x44, &mv, &a8, mode_cuff, dt_cuff);
        let mut flat = Vec::with_capacity(
            o.map_q21.len()
                + o.sbp_med.len()
                + o.dbp_med.len()
                + o.hr_q7.len()
                + o.ecg_q7.len()
                + 9
                + o.hypo65_step_logits.len()
                + o.nadir_logits.len()
                + o.traj_k8.len(),
        );
        flat.extend_from_slice(&o.map_q21);
        flat.extend_from_slice(&o.sbp_med);
        flat.extend_from_slice(&o.dbp_med);
        flat.extend_from_slice(&o.hr_q7);
        flat.extend_from_slice(&o.ecg_q7);
        flat.extend_from_slice(&o.event_logits);
        flat.extend_from_slice(&o.hypo65_step_logits);
        flat.extend_from_slice(&o.nadir_logits);
        flat.extend_from_slice(&o.traj_k8);
        Ok(flat)
    }
}

#[wasm_bindgen]
pub struct HamWav14LEngine {
    inner: HamWav14Model,
}

#[wasm_bindgen]
impl HamWav14LEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(weights: &[u8]) -> Result<HamWav14LEngine, JsError> {
        HamWav14Model::from_bytes(weights)
            .map(|inner| HamWav14LEngine { inner })
            .map_err(|e| JsError::new(&e))
    }

    /// Run `SwinusHAMWav14LModel` directly on normalized tensors:
    /// `ctx_wav [14 * ctx_n]`, `ctx_obs [14 * ctx_n]`, `slow_cov [7 * ctx_s]`, `slow_obs [7 * ctx_s]`,
    /// `mod_present [14]`, `anc_vec [5]`.
    /// Returns flat `[fut_wav_q3 (14*hor_n*3), map_q3 (hor_s*3), sbp_med (hor_s), dbp_med (hor_s), hr_q3 (hor_s*3)]`.
    pub fn forward_tensors(
        &self,
        ctx_wav: &[f32],
        ctx_obs: &[f32],
        slow_cov: &[f32],
        slow_obs: &[f32],
        mod_present: &[f32],
        anc_vec: &[f32],
    ) -> Result<Vec<f32>, JsError> {
        let ctx_n = self.inner.cfg.ctx_n;
        let ctx_s = ctx_n / 125;
        if ctx_wav.len() != N_WAV_CH * ctx_n || ctx_obs.len() != N_WAV_CH * ctx_n {
            return Err(JsError::new("ctx_wav/ctx_obs length mismatch"));
        }
        if slow_cov.len() != 7 * ctx_s || slow_obs.len() != 7 * ctx_s {
            return Err(JsError::new("slow_cov/slow_obs length mismatch"));
        }
        if mod_present.len() != N_WAV_CH || anc_vec.len() != 5 {
            return Err(JsError::new("mod_present (14) or anc_vec (5) length mismatch"));
        }
        let mp: [f32; N_WAV_CH] = mod_present.try_into().unwrap();
        let av: [f32; 5] = anc_vec.try_into().unwrap();
        let o = self.inner.forward(ctx_wav, ctx_obs, slow_cov, slow_obs, &mp, &av);
        let mut flat = Vec::with_capacity(
            o.fut_wav_q3.len() + o.map_q3.len() + o.sbp_med.len() + o.dbp_med.len() + o.hr_q3.len(),
        );
        flat.extend_from_slice(&o.fut_wav_q3);
        flat.extend_from_slice(&o.map_q3);
        flat.extend_from_slice(&o.sbp_med);
        flat.extend_from_slice(&o.dbp_med);
        flat.extend_from_slice(&o.hr_q3);
        Ok(flat)
    }
}
