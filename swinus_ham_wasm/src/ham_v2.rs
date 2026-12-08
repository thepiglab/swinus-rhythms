//! Pure-Rust inference for `SwinusHAMv2Edge` (`SWH3` binary format).
//! Exact 1-to-1 mirror of `SwinusHAMv2Edge.forward_onnx_tensors` in `swinus_ham_v2.py`:
//!   - 44-ch causal inputs (16 hemodynamic + 8 ECG + 20 anesthesia/vasopressor/vent/BIS/CO/SVV/PI/ICP)
//!   - Strictly causal 5-tick trimmed-mean arterial flush despiker on MAP/SBP/DBP
//!   - On-the-fly 16-ch physiological & pharmacodynamic precursor bank (44 -> 60 ch)
//!   - Patch Transformer + Lossless Dilated Boundary Conv + Horizon Cross-Attention Decoder (`K_h = 16`)
//!   - Outputs calibrated `map_q21`, `sbp_med`, `dbp_med`, `hr_q7`, `ecg_q7`, 9 `event_logits`,
//!     minute-by-minute `hypo65_step_logits`, exact `nadir_logits`, and `K = 8` curved `traj_k8`!

use crate::ham_trend::cdf_event_priors;
use crate::ops::{
    asinh_onnx, gelu, sigmoid, softmax_inplace, softplus, Conv1d, LayerNorm, Linear, Tensors,
    TransformerBlock,
};
use serde::Deserialize;

pub const N_HAM44_CH: usize = 44;
pub const N_PREC_CH: usize = 16;
pub const N_V2_IN_CH: usize = N_HAM44_CH + N_PREC_CH; // 60

const HAM_TGT_IDX: [usize; 6] = [0, 3, 22, 21, 17, 23];
const TGT_MIN_SC: [f32; 6] = [2.0, 2.0, 0.04, 4.0, 4.0, 8.0];
const TGT_MAX_SC: [f32; 6] = [35.0, 35.0, 0.60, 40.0, 80.0, 80.0];
const TGT_LO: [f32; 6] = [20.0, 25.0, -1.50, 40.0, 2.0, 60.0];
const TGT_HI: [f32; 6] = [240.0, 240.0, 1.50, 220.0, 350.0, 450.0];
const CAUSAL_DEFAULT_SC: [f32; 20] = [
    20.0, 2.0, 20.0, 3.0, 0.5, 1.0, 1.0, 10.0, 10.0, 5.0,
    15.0, 10.0, 3.0, 6.0, 120.0, 15.0, 1.5, 6.0, 2.0, 8.0,
];
const DILATIONS: [usize; 5] = [1, 2, 4, 8, 16];

#[derive(Deserialize, Clone, Debug)]
pub struct HamV2Config {
    pub name: String,
    pub ctx_len: usize,
    pub hor_len: usize,
    pub patch_len: usize,
    pub d_model: usize,
    pub depth: usize,
    pub n_heads: usize,
    pub recent_len: usize,
    pub n_queries: usize,
    pub cuff_interval: usize,
}

pub struct HamV2Out {
    pub map_q21: Vec<f32>,            // [H * 21]
    pub sbp_med: Vec<f32>,            // [H]
    pub dbp_med: Vec<f32>,            // [H]
    pub hr_q7: Vec<f32>,              // [H * 7]
    pub ecg_q7: Vec<f32>,             // [H * 4 * 7]
    pub event_logits: Vec<f32>,       // [9]
    pub hypo65_step_logits: Vec<f32>, // [H]
    pub nadir_logits: Vec<f32>,       // [H]
    pub traj_k8: Vec<f32>,            // [8 * H]
}

pub struct HamV2Model {
    pub cfg: HamV2Config,
    patch_in0: Linear,
    patch_in1: LayerNorm,
    patch_in3: Linear,
    pos_emb: Vec<f32>,
    blocks: Vec<TransformerBlock>,
    norm: LayerNorm,
    bnd_in: Conv1d,
    bnd_convs: Vec<Conv1d>,
    bnd_lns: Vec<LayerNorm>,
    glob_fuse0: Linear,
    glob_fuse1: LayerNorm,
    // HAMv2HorizonDecoder
    hor_queries: Vec<f32>,
    q_norm: LayerNorm,
    m_norm: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    ffn_norm: LayerNorm,
    ffn0: Linear,
    ffn3: Linear,
    step_pos: Vec<f32>,
    step_norm: LayerNorm,
    map_q21_step: Linear,
    bp_coh_step: Linear,
    aux5_q7_step: Linear,
    hypo65_step_head: Linear,
    nadir_step_head: Linear,
    traj_k8_0: Linear,
    traj_k8_2: Linear,
    event_head: Linear,
}

fn causal_despike_channel(row: &[f32], thresh: f32) -> (Vec<f32>, Vec<bool>) {
    let l = row.len();
    let mut clean_x = vec![0f32; l];
    let mut clean_ok = vec![false; l];
    for t in 0..l {
        let obs_t = row[t].is_finite();
        let w4 = if obs_t { row[t] } else { 0.0 };
        let mut c = [w4; 5];
        let mut m_sum = if obs_t { 1.0f32 } else { 0.0 };
        for lag in 1..=4usize {
            if t >= lag {
                let v = row[t - lag];
                if v.is_finite() {
                    c[4 - lag] = v;
                    m_sum += 1.0;
                }
            }
        }
        let mut s5 = 0f32;
        let mut mn5 = c[0];
        let mut mx5 = c[0];
        for &cv in &c {
            s5 += cv;
            if cv < mn5 {
                mn5 = cv;
            }
            if cv > mx5 {
                mx5 = cv;
            }
        }
        let trim3 = (s5 - mn5 - mx5) / 3.0;
        let is_spike = obs_t && m_sum >= 3.5 && (w4 - trim3).abs() > thresh;
        let ok = obs_t && !is_spike;
        clean_ok[t] = ok;
        clean_x[t] = if ok { w4 } else { trim3 };
    }
    (clean_x, clean_ok)
}

#[inline]
fn causal_diff_k(v: &[f32], o: &[f32], t: usize, k: usize) -> f32 {
    if t >= k && o[t] > 0.5 && o[t - k] > 0.5 {
        v[t] - v[t - k]
    } else {
        0.0
    }
}

impl HamV2Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (cfg, mut t) = Tensors::parse::<HamV2Config>(bytes, b"SWH3")?;
        let d = cfg.d_model;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(TransformerBlock::load(&mut t, &format!("blocks.{i}"), d, cfg.n_heads)?);
        }
        let mut bnd_convs = Vec::with_capacity(5);
        let mut bnd_lns = Vec::with_capacity(5);
        for i in 0..5 {
            bnd_convs.push(Conv1d::load(&mut t, &format!("boundary_net.convs.{i}"))?);
            bnd_lns.push(LayerNorm::load(&mut t, &format!("boundary_net.lns.{i}"))?);
        }
        Ok(HamV2Model {
            patch_in0: Linear::load(&mut t, "patch_in.0")?,
            patch_in1: LayerNorm::load(&mut t, "patch_in.1")?,
            patch_in3: Linear::load(&mut t, "patch_in.3")?,
            pos_emb: t.vec("pos_emb")?,
            blocks,
            norm: LayerNorm::load(&mut t, "norm")?,
            bnd_in: Conv1d::load(&mut t, "boundary_net.in_proj")?,
            bnd_convs,
            bnd_lns,
            glob_fuse0: Linear::load(&mut t, "glob_fuse.0")?,
            glob_fuse1: LayerNorm::load(&mut t, "glob_fuse.1")?,
            hor_queries: t.vec("hor_dec.hor_queries")?,
            q_norm: LayerNorm::load(&mut t, "hor_dec.q_norm")?,
            m_norm: LayerNorm::load(&mut t, "hor_dec.m_norm")?,
            q_proj: Linear::load(&mut t, "hor_dec.q_proj")?,
            k_proj: Linear::load(&mut t, "hor_dec.k_proj")?,
            v_proj: Linear::load(&mut t, "hor_dec.v_proj")?,
            o_proj: Linear::load(&mut t, "hor_dec.o_proj")?,
            ffn_norm: LayerNorm::load(&mut t, "hor_dec.ffn_norm")?,
            ffn0: Linear::load(&mut t, "hor_dec.ffn.0")?,
            ffn3: Linear::load(&mut t, "hor_dec.ffn.3")?,
            step_pos: t.vec("hor_dec.step_pos")?,
            step_norm: LayerNorm::load(&mut t, "hor_dec.step_norm")?,
            map_q21_step: Linear::load(&mut t, "hor_dec.map_q21_step")?,
            bp_coh_step: Linear::load(&mut t, "hor_dec.bp_coh_step")?,
            aux5_q7_step: Linear::load(&mut t, "hor_dec.aux5_q7_step")?,
            hypo65_step_head: Linear::load(&mut t, "hor_dec.hypo65_step_head")?,
            nadir_step_head: Linear::load(&mut t, "hor_dec.nadir_step_head")?,
            traj_k8_0: Linear::load(&mut t, "hor_dec.traj_k8_step.0")?,
            traj_k8_2: Linear::load(&mut t, "hor_dec.traj_k8_step.2")?,
            event_head: Linear::load(&mut t, "event_head")?,
            cfg,
        })
    }

    /// Exact forward pass matching `SwinusHAMv2Edge.forward_onnx_tensors`.
    /// `x44` is channel-major `[44, L]` (NaN for missing/masked).
    pub fn forward(
        &self,
        x44: &[f32],
        mod_vec6: &[f32; 6],
        anchors8: &[f32; 8],
        mode_cuff: f32,
        dt_cuff: f32,
    ) -> HamV2Out {
        let l = self.cfg.ctx_len;
        let h = self.cfg.hor_len;
        let d = self.cfg.d_model;
        let p = self.cfg.patch_len;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let k_h = self.cfg.n_queries;
        debug_assert_eq!(x44.len(), N_HAM44_CH * l);

        // 1. Strictly causal 5-tick trimmed-mean flush despiking on MAP (0), SBP (1), DBP (2)
        let mut raw = x44.to_vec();
        let (map_c, map_ok) = causal_despike_channel(&x44[0..l], 22.0);
        let (sbp_c, sbp_ok) = causal_despike_channel(&x44[l..2 * l], 35.0);
        let (dbp_c, dbp_ok) = causal_despike_channel(&x44[2 * l..3 * l], 20.0);
        for t in 0..l {
            raw[t] = if map_ok[t] { map_c[t] } else { f32::NAN };
            raw[l + t] = if sbp_ok[t] { sbp_c[t] } else { f32::NAN };
            raw[2 * l + t] = if dbp_ok[t] { dbp_c[t] } else { f32::NAN };
        }

        // Despiked causal MAP anchor over last min(5, L) ticks
        let tail_k = 5usize.min(l);
        let mut tail_sum = 0f32;
        let mut tail_cnt = 0f32;
        for t in (l - tail_k)..l {
            if map_ok[t] {
                tail_sum += map_c[t];
                tail_cnt += 1.0;
            }
        }
        let clean_last_map = if tail_cnt >= 1.5 {
            tail_sum / tail_cnt
        } else {
            anchors8[0]
        }
        .clamp(TGT_LO[0], TGT_HI[0]);

        // 2. Per-channel anchor & robust scale over all L steps
        let mut x_zero = vec![0f32; N_HAM44_CH * l];
        let mut obs_f = vec![0f32; N_HAM44_CH * l];
        let mut anc44 = [0f32; N_HAM44_CH];
        let mut sd44 = [1f32; N_HAM44_CH];
        let mut min_sc = [1.0f32; N_HAM44_CH];
        let mut max_sc = [50.0f32; N_HAM44_CH];
        for (k, &ci) in HAM_TGT_IDX.iter().enumerate() {
            min_sc[ci] = TGT_MIN_SC[k];
            max_sc[ci] = TGT_MAX_SC[k];
        }
        for (ci, &dsc) in CAUSAL_DEFAULT_SC.iter().enumerate() {
            min_sc[24 + ci] = dsc * 0.25;
            max_sc[24 + ci] = dsc * 8.0;
        }

        for c in 0..N_HAM44_CH {
            let mut sum = 0f32;
            let mut cnt = 0f32;
            for t in 0..l {
                let v = raw[c * l + t];
                if v.is_finite() {
                    x_zero[c * l + t] = v;
                    obs_f[c * l + t] = 1.0;
                    sum += v;
                    cnt += 1.0;
                }
            }
            let mean = sum / cnt.max(1.0);
            let mut sq = 0f32;
            for t in 0..l {
                if obs_f[c * l + t] > 0.5 {
                    let df = x_zero[c * l + t] - mean;
                    sq += df * df;
                }
            }
            let sd = ((sq / cnt.max(1.0)).max(0.0) + 1e-6).sqrt();
            anc44[c] = mean;
            sd44[c] = sd.min(max_sc[c]).max(min_sc[c]);
        }
        for c in 24..34 {
            anc44[c] = 0.0;
        }
        anc44[0] = clean_last_map;
        anc44[3] = anchors8[1];
        anc44[22] = anchors8[2];
        anc44[21] = anchors8[3];
        anc44[17] = anchors8[4];
        anc44[23] = anchors8[5];
        anc44[1] = anchors8[6];
        anc44[2] = anchors8[7];

        let mut tgt_sc6 = [0f32; 6];
        for (k, &ci) in HAM_TGT_IDX.iter().enumerate() {
            tgt_sc6[k] = sd44[ci].max(1e-3);
        }
        let sc_map = tgt_sc6[0];

        // 3. Build 60-channel normalized signal & observation mask (44 raw + 16 causal precursors)
        let mut x60 = vec![0f32; N_V2_IN_CH * l];
        let mut o60 = vec![0f32; N_V2_IN_CH * l];
        for c in 0..N_HAM44_CH {
            let inv_sd = 1.0 / sd44[c];
            let anc = anc44[c];
            for t in 0..l {
                let ov = obs_f[c * l + t];
                o60[c * l + t] = ov;
                if ov > 0.5 {
                    let u = ((x_zero[c * l + t] - anc) * inv_sd).clamp(-250.0, 250.0);
                    x60[c * l + t] = asinh_onnx(u).clamp(-6.0, 6.0);
                }
            }
        }

        let sc_m = tgt_sc6[0].max(3.0);
        let sc_h = tgt_sc6[1].max(3.0);
        let m_v = &x_zero[0..l];
        let m_o = &obs_f[0..l];
        let s_v = &x_zero[l..2 * l];
        let s_o = &obs_f[l..2 * l];
        let d_v = &x_zero[2 * l..3 * l];
        let d_o = &obs_f[2 * l..3 * l];
        let h_v = &x_zero[3 * l..4 * l];
        let h_o = &obs_f[3 * l..4 * l];
        let c25_v = &x_zero[25 * l..26 * l];
        let c25_o = &obs_f[25 * l..26 * l];
        let c27_v = &x_zero[27 * l..28 * l];
        let c27_o = &obs_f[27 * l..28 * l];
        let c29_v = &x_zero[29 * l..30 * l];
        let c29_o = &obs_f[29 * l..30 * l];
        let c30_v = &x_zero[30 * l..31 * l];
        let c30_o = &obs_f[30 * l..31 * l];
        let c31_v = &x_zero[31 * l..32 * l];
        let c31_o = &obs_f[31 * l..32 * l];
        let c36_v = &x_zero[36 * l..37 * l];
        let c36_o = &obs_f[36 * l..37 * l];
        let c37_v = &x_zero[37 * l..38 * l];
        let c37_o = &obs_f[37 * l..38 * l];
        let c42_v = &x_zero[42 * l..43 * l];
        let c42_o = &obs_f[42 * l..43 * l];

        for t in 0..l {
            let mv3 = (causal_diff_k(m_v, m_o, t, 3) / sc_m).clamp(-5.0, 5.0);
            let mv12 = (causal_diff_k(m_v, m_o, t, 12) / sc_m).clamp(-5.0, 5.0);
            let mv36 = (causal_diff_k(m_v, m_o, t, 36) / sc_m).clamp(-5.0, 5.0);
            let macc = (mv3 - 0.25 * mv12).clamp(-5.0, 5.0);
            let hv3 = (causal_diff_k(h_v, h_o, t, 3) / sc_h).clamp(-5.0, 5.0);
            let hv12 = (causal_diff_k(h_v, h_o, t, 12) / sc_h).clamp(-5.0, 5.0);

            let pp_ok = s_o[t] > 0.5 && d_o[t] > 0.5;
            let pp_n = if pp_ok { (((s_v[t] - d_v[t]) - 45.0) / 25.0).clamp(-4.0, 4.0) } else { 0.0 };
            let si_ok = h_o[t] > 0.5 && s_o[t] > 0.5;
            let si_n = if si_ok { ((h_v[t] / s_v[t].max(40.0) - 0.70) / 0.30).clamp(-4.0, 5.0) } else { 0.0 };
            let msi_ok = h_o[t] > 0.5 && m_o[t] > 0.5;
            let msi_n = if msi_ok { ((h_v[t] / m_v[t].max(30.0) - 1.00) / 0.40).clamp(-4.0, 5.0) } else { 0.0 };
            let baro = (hv12 - mv12).clamp(-5.0, 5.0) * (m_o[t] * h_o[t]);

            let d_ppf = (causal_diff_k(c25_v, c25_o, t, 12) / 1.5).clamp(-5.0, 5.0);
            let d_remi = (causal_diff_k(c27_v, c27_o, t, 12) / 2.0).clamp(-5.0, 5.0);
            let ag_ok = c29_o[t] > 0.5 && c30_o[t] > 0.5;
            let ag_g = if ag_ok { ((c29_v[t] - c30_v[t]) / 0.8).clamp(-5.0, 5.0) } else { 0.0 };
            let d_vaso = (causal_diff_k(c31_v, c31_o, t, 6) / 5.0).clamp(-5.0, 5.0);
            let d_vent = (causal_diff_k(c36_v, c36_o, t, 6) / 3.0
                + 0.5 * causal_diff_k(c37_v, c37_o, t, 6) / 6.0)
                .clamp(-5.0, 5.0);
            let d_pi = (causal_diff_k(c42_v, c42_o, t, 12) / 1.5).clamp(-5.0, 5.0);

            let pv = [
                mv3, mv12, mv36, macc, hv3, hv12, pp_n, si_n, msi_n, baro,
                d_ppf, d_remi, ag_g, d_vaso, d_vent, d_pi,
            ];
            let po = [
                m_o[t], m_o[t], m_o[t], m_o[t], h_o[t], h_o[t],
                if pp_ok { 1.0 } else { 0.0 },
                if si_ok { 1.0 } else { 0.0 },
                if msi_ok { 1.0 } else { 0.0 },
                m_o[t] * h_o[t],
                c25_o[t], c27_o[t],
                if ag_ok { 1.0 } else { 0.0 },
                c31_o[t],
                c36_o[t].max(c37_o[t]),
                c42_o[t],
            ];
            for k in 0..N_PREC_CH {
                x60[(N_HAM44_CH + k) * l + t] = pv[k];
                o60[(N_HAM44_CH + k) * l + t] = po[k];
            }
        }

        // 4. Stream 1: Patch Transformer over 60 channels
        let pad_l = (p - (l % p)) % p;
        let l_pad = l + pad_l;
        let n_p = l_pad / p;
        let p_in_dim = 2 * N_V2_IN_CH * p + 8;
        let dt_feat = (1.0 + dt_cuff.max(0.0)).ln() / 5.0;
        let mut p_buf = vec![0f32; p_in_dim];
        let mut h_tmp = vec![0f32; d];
        let mut tok = vec![0f32; n_p * d];

        for ni in 0..n_p {
            let mut idx = 0usize;
            for c in 0..N_V2_IN_CH {
                for j in 0..p {
                    let tp = ni * p + j;
                    p_buf[idx] = if tp < pad_l { 0.0 } else { x60[c * l + (tp - pad_l)] };
                    idx += 1;
                }
            }
            for c in 0..N_V2_IN_CH {
                for j in 0..p {
                    let tp = ni * p + j;
                    p_buf[idx] = if tp < pad_l { 0.0 } else { o60[c * l + (tp - pad_l)] };
                    idx += 1;
                }
            }
            for k in 0..6 {
                p_buf[idx] = mod_vec6[k];
                idx += 1;
            }
            p_buf[idx] = mode_cuff;
            p_buf[idx + 1] = dt_feat;

            self.patch_in0.apply(&p_buf, &mut h_tmp);
            self.patch_in1.apply_inplace(&mut h_tmp);
            for v in h_tmp.iter_mut() {
                *v = gelu(*v);
            }
            let out_row = &mut tok[ni * d..(ni + 1) * d];
            self.patch_in3.apply(&h_tmp, out_row);
            let pe = &self.pos_emb[ni * d..(ni + 1) * d];
            for i in 0..d {
                out_row[i] += pe[i];
            }
        }
        for blk in &self.blocks {
            blk.forward_inplace(&mut tok, n_p);
        }
        for ni in 0..n_p {
            self.norm.apply_inplace(&mut tok[ni * d..(ni + 1) * d]);
        }
        let mut g_tok = vec![0f32; d];
        for ni in 0..n_p {
            for i in 0..d {
                g_tok[i] += tok[ni * d + i];
            }
        }
        let inv_np = 1.0 / (n_p as f32);
        for i in 0..d {
            g_tok[i] = 0.5 * (tok[(n_p - 1) * d + i] + g_tok[i] * inv_np);
        }

        // 5. Stream 2: HAMv2BoundaryNet (time-major [rl, 128])
        let rl = self.cfg.recent_len.min(l);
        let b_off = l - rl;
        let bx_c = 2 * N_V2_IN_CH + 8;
        let mut bx = vec![0f32; rl * bx_c];
        for t in 0..rl {
            let row = &mut bx[t * bx_c..(t + 1) * bx_c];
            let ts = b_off + t;
            for c in 0..N_V2_IN_CH {
                row[c] = x60[c * l + ts];
                row[N_V2_IN_CH + c] = o60[c * l + ts];
            }
            for k in 0..6 {
                row[2 * N_V2_IN_CH + k] = mod_vec6[k];
            }
            row[2 * N_V2_IN_CH + 6] = mode_cuff;
            row[2 * N_V2_IN_CH + 7] = dt_feat;
        }
        let mut bh = vec![0f32; rl * d];
        self.bnd_in.apply_time_major(&bx, rl, 0, 0, 1, 1, &mut bh);
        let mut hn = vec![0f32; rl * d];
        for (&dil, (conv, ln)) in DILATIONS.iter().zip(self.bnd_convs.iter().zip(&self.bnd_lns)) {
            let pad = 2 * dil;
            conv.apply_time_major(&bh, rl, pad, 0, dil, 1, &mut hn);
            for t in 0..rl {
                let h_row = &mut hn[t * d..(t + 1) * d];
                for v in h_row.iter_mut() {
                    *v = gelu(*v);
                }
                ln.apply_inplace(h_row);
                let b_row = &mut bh[t * d..(t + 1) * d];
                for i in 0..d {
                    b_row[i] += h_row[i];
                }
            }
        }
        let b_last = &bh[(rl - 1) * d..rl * d];

        // Downsampled boundary memory tokens: h[:, :, -(16 * stride) :: stride]
        let b_stride = (rl / 16).max(1);
        let b_start = rl.saturating_sub(16 * b_stride);
        let mut b_mem_idx = Vec::with_capacity(16);
        let mut ti = b_start;
        while ti < rl {
            b_mem_idx.push(ti);
            ti += b_stride;
        }

        // 6. Global fusion -> glob [D]
        let mut gf_in = Vec::with_capacity(2 * d + 8);
        gf_in.extend_from_slice(&g_tok);
        gf_in.extend_from_slice(b_last);
        gf_in.extend_from_slice(mod_vec6);
        gf_in.push(mode_cuff);
        gf_in.push(sc_map.ln());
        let mut glob = vec![0f32; d];
        self.glob_fuse0.apply(&gf_in, &mut glob);
        self.glob_fuse1.apply_inplace(&mut glob);
        for v in glob.iter_mut() {
            *v = gelu(*v);
        }

        // 7. HAMv2HorizonDecoder: Cross-Attention over mem = [tok; b_mem]
        let m_len = n_p + b_mem_idx.len();
        let mut mem = Vec::with_capacity(m_len * d);
        mem.extend_from_slice(&tok);
        for &bi in &b_mem_idx {
            mem.extend_from_slice(&bh[bi * d..(bi + 1) * d]);
        }

        let mut q_in = vec![0f32; k_h * d];
        let mut q_proj_out = vec![0f32; k_h * d];
        let mut norm_tmp = vec![0f32; d];
        for qi in 0..k_h {
            for i in 0..d {
                q_in[qi * d + i] = self.hor_queries[qi * d + i] + glob[i];
            }
            self.q_norm.apply(&q_in[qi * d..(qi + 1) * d], &mut norm_tmp);
            self.q_proj.apply(&norm_tmp, &mut q_proj_out[qi * d..(qi + 1) * d]);
        }

        let mut k_mat = vec![0f32; m_len * d];
        let mut v_mat = vec![0f32; m_len * d];
        for mi in 0..m_len {
            self.m_norm.apply(&mem[mi * d..(mi + 1) * d], &mut norm_tmp);
            self.k_proj.apply(&norm_tmp, &mut k_mat[mi * d..(mi + 1) * d]);
            self.v_proj.apply(&norm_tmp, &mut v_mat[mi * d..(mi + 1) * d]);
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let mut ctx = vec![0f32; k_h * d];
        let mut scores = vec![0f32; m_len];
        for qi in 0..k_h {
            for head in 0..nh {
                let h_off = head * hd;
                let qv = &q_proj_out[qi * d + h_off..qi * d + h_off + hd];
                for mi in 0..m_len {
                    let kv = &k_mat[mi * d + h_off..mi * d + h_off + hd];
                    let mut dot = 0f32;
                    for i in 0..hd {
                        dot += qv[i] * kv[i];
                    }
                    scores[mi] = dot * scale;
                }
                softmax_inplace(&mut scores);
                let out_h = &mut ctx[qi * d + h_off..qi * d + h_off + hd];
                for (mi, &w) in scores.iter().enumerate() {
                    let vv = &v_mat[mi * d + h_off..mi * d + h_off + hd];
                    for i in 0..hd {
                        out_h[i] += w * vv[i];
                    }
                }
            }
        }

        let mut hq = vec![0f32; k_h * d];
        let mut ffn_mid = vec![0f32; 2 * d];
        for qi in 0..k_h {
            self.o_proj.apply(&ctx[qi * d..(qi + 1) * d], &mut norm_tmp);
            for i in 0..d {
                hq[qi * d + i] = q_in[qi * d + i] + norm_tmp[i];
            }
            self.ffn_norm.apply(&hq[qi * d..(qi + 1) * d], &mut norm_tmp);
            self.ffn0.apply(&norm_tmp, &mut ffn_mid);
            for v in ffn_mid.iter_mut() {
                *v = gelu(*v);
            }
            self.ffn3.apply(&ffn_mid, &mut norm_tmp);
            for i in 0..d {
                hq[qi * d + i] += norm_tmp[i];
            }
        }

        // Bilinear basis upsample [K_h, D] -> [H, D] + step_pos + step_norm + per-step heads!
        let mut map_q21 = vec![0f32; h * 21];
        let mut sbp_med = vec![0f32; h];
        let mut dbp_med = vec![0f32; h];
        let mut hr_q7 = vec![0f32; h * 7];
        let mut ecg_q7 = vec![0f32; h * 4 * 7];
        let mut hypo65_step_logits = vec![0f32; h];
        let mut nadir_logits = vec![0f32; h];
        let mut traj_k8 = vec![0f32; 8 * h];

        let up_base = (anchors8[6] - clean_last_map).clamp(10.0, 120.0).ln();
        let dn_base = (clean_last_map - anchors8[7]).clamp(8.0, 80.0).ln();

        let mut hs = vec![0f32; d];
        let mut rq21 = [0f32; 21];
        let mut rel21 = [0f32; 21];
        let mut coh_d = [0f32; 2];
        let mut rq5 = [0f32; 35];
        let mut rel7 = [0f32; 7];
        let mut h65_out = [0f32; 1];
        let mut nad_out = [0f32; 1];
        let mut tk_mid = vec![0f32; d];
        let mut tk_out = [0f32; 8];

        let mut map_min = f32::INFINITY;
        let mut hr_max = f32::NEG_INFINITY;
        let mut hr_min = f32::INFINITY;
        let mut st_max_dev = 0f32;

        for t in 0..h {
            let pos = if h > 1 {
                (t as f32) * ((k_h - 1) as f32) / ((h - 1) as f32)
            } else {
                0.0
            };
            let lo = (pos.floor() as usize).min(k_h - 1);
            let hi = (lo + 1).min(k_h - 1);
            let frac = pos - (lo as f32);
            let w_lo = 1.0 - frac;
            let sp = &self.step_pos[t * d..(t + 1) * d];
            for i in 0..d {
                hs[i] = w_lo * hq[lo * d + i] + frac * hq[hi * d + i] + sp[i];
            }
            self.step_norm.apply_inplace(&mut hs);

            // Non-crossing MAP q21 with direct median freedom
            self.map_q21_step.apply(&hs, &mut rq21);
            let mut acc = rq21[0];
            rel21[0] = acc;
            for q in 1..21 {
                acc += softplus(rq21[q] - 1.5) * 0.25;
                rel21[q] = acc;
            }
            let shift21 = -rel21[10] + rq21[10] * 0.25;
            let mut p_cdf_sum = 0f32;
            for q in 0..21 {
                let v = (clean_last_map + sc_map * (rel21[q] + shift21)).clamp(TGT_LO[0], TGT_HI[0]);
                map_q21[t * 21 + q] = v;
                p_cdf_sum += sigmoid((65.0 - v) / 1.5);
            }
            let mm = map_q21[t * 21 + 10];
            if mm < map_min {
                map_min = mm;
            }

            // Coherent SBP > MAP > DBP
            self.bp_coh_step.apply(&hs, &mut coh_d);
            sbp_med[t] = mm + (up_base + coh_d[0] * 0.4).clamp(5.0f32.ln(), 160.0f32.ln()).exp();
            dbp_med[t] = mm - (dn_base + coh_d[1] * 0.4).clamp(4.0f32.ln(), 100.0f32.ln()).exp();

            // Non-crossing 5 auxiliary targets [HR, ST, QRS, RMSSD, PTT] x 7 quantiles
            self.aux5_q7_step.apply(&hs, &mut rq5);
            for k in 0..5 {
                let anc = anchors8[1 + k];
                let sc = tgt_sc6[1 + k];
                let lo_c = TGT_LO[1 + k];
                let hi_c = TGT_HI[1 + k];
                let base = k * 7;
                let mut a7 = rq5[base];
                rel7[0] = a7;
                for q in 1..7 {
                    a7 += softplus(rq5[base + q] - 1.2) * 0.35;
                    rel7[q] = a7;
                }
                let shift7 = -rel7[3] + rq5[base + 3] * 0.25;
                for q in 0..7 {
                    let v = (anc + sc * (rel7[q] + shift7)).clamp(lo_c, hi_c);
                    if k == 0 {
                        hr_q7[t * 7 + q] = v;
                    } else {
                        ecg_q7[(t * 4 + (k - 1)) * 7 + q] = v;
                    }
                }
            }
            let hrm = hr_q7[t * 7 + 3];
            if hrm > hr_max {
                hr_max = hrm;
            }
            if hrm < hr_min {
                hr_min = hrm;
            }
            let st_dev = (ecg_q7[(t * 4) * 7 + 3] - anchors8[2]).abs();
            if st_dev > st_max_dev {
                st_max_dev = st_dev;
            }

            // Minute-by-minute hypo65 hazard, exact nadir logits & K=8 curved trajectories
            let p_cdf = (p_cdf_sum / 21.0).clamp(0.005, 0.995);
            let cdf_logit = (p_cdf / (1.0 - p_cdf)).ln();
            self.hypo65_step_head.apply(&hs, &mut h65_out);
            hypo65_step_logits[t] = cdf_logit + h65_out[0];

            self.nadir_step_head.apply(&hs, &mut nad_out);
            nadir_logits[t] = -(mm - clean_last_map) / 4.0 + nad_out[0];

            self.traj_k8_0.apply(&hs, &mut tk_mid);
            for v in tk_mid.iter_mut() {
                *v = gelu(*v);
            }
            self.traj_k8_2.apply(&tk_mid, &mut tk_out);
            for k in 0..8 {
                traj_k8[k * h + t] = (mm + sc_map * tk_out[k]).clamp(TGT_LO[0], TGT_HI[0]);
            }
        }

        // 8. 9 CDF + Step-Hazard Anchored Clinical Deterioration Logits
        let h_s = 30usize.min(h);
        let h_m = 90usize.min(h);
        let max_slice = |s: &[f32]| -> f32 {
            s.iter().copied().fold(f32::NEG_INFINITY, f32::max).clamp(-6.0, 6.0)
        };
        let sh_s = max_slice(&hypo65_step_logits[..h_s]);
        let sh_m = max_slice(&hypo65_step_logits[..h_m]);
        let sh_f = max_slice(&hypo65_step_logits[..h]);

        let mut ev_in = Vec::with_capacity(d + 16);
        ev_in.extend_from_slice(&glob);
        ev_in.push((clean_last_map - 65.0) / 10.0);
        ev_in.push((clean_last_map - 60.0) / 10.0);
        ev_in.push(sc_map / 10.0);
        ev_in.push((map_min - clean_last_map) / 10.0);
        ev_in.push((hr_max - 110.0) / 15.0);
        ev_in.push((50.0 - hr_min) / 15.0);
        ev_in.push((st_max_dev - 0.10) / 0.10);
        ev_in.extend_from_slice(mod_vec6);
        ev_in.push(sh_s);
        ev_in.push(sh_m);
        ev_in.push(sh_f);

        let mut ev_res = [0f32; 9];
        self.event_head.apply(&ev_in, &mut ev_res);
        let priors = cdf_event_priors(&map_q21, &hr_q7, &ecg_q7, anchors8[2], h);
        let mut event_logits = vec![0f32; 9];
        for i in 0..9 {
            event_logits[i] = priors[i] + ev_res[i];
        }

        HamV2Out {
            map_q21,
            sbp_med,
            dbp_med,
            hr_q7,
            ecg_q7,
            event_logits,
            hypo65_step_logits,
            nadir_logits,
            traj_k8,
        }
    }
}
