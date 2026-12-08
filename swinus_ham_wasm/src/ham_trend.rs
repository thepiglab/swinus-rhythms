//! Pure-Rust inference for `SwinusHAMEdgeModel` (`SWH2` binary format).
//! Exact 1-to-1 mirror of `SwinusHAMEdgeModel.forward_onnx_tensors` in `swinus_ham_trend.py`.

use crate::ops::{asinh_onnx, gelu, sigmoid, softplus, Conv1d, LayerNorm, Linear, Tensors, TransformerBlock};
use serde::Deserialize;

pub const N_HAM_CH: usize = 24;
const HAM_TGT_IDX: [usize; 6] = [0, 3, 22, 21, 17, 23];
const TGT_MIN_SC: [f32; 6] = [2.0, 2.0, 0.04, 4.0, 4.0, 8.0];
const TGT_MAX_SC: [f32; 6] = [35.0, 35.0, 0.60, 40.0, 80.0, 80.0];
const TGT_LO: [f32; 6] = [20.0, 25.0, -1.50, 40.0, 2.0, 60.0];
const TGT_HI: [f32; 6] = [240.0, 240.0, 1.50, 220.0, 350.0, 450.0];
const DILATIONS: [usize; 5] = [1, 2, 4, 8, 16];

#[derive(Deserialize, Clone, Debug)]
pub struct HamTrendConfig {
    pub name: String,
    pub ctx_len: usize,
    pub hor_len: usize,
    pub patch_len: usize,
    pub d_model: usize,
    pub depth: usize,
    pub n_heads: usize,
    pub recent_len: usize,
    pub cuff_interval: usize,
}

pub struct HamTrendOut {
    pub map_q21: Vec<f32>,      // [H * 21]
    pub sbp_med: Vec<f32>,      // [H]
    pub dbp_med: Vec<f32>,      // [H]
    pub hr_q7: Vec<f32>,        // [H * 7]
    pub ecg_q7: Vec<f32>,       // [H * 4 * 7] = [ST_MV, QRS_MS, RMSSD, PTT_MS]
    pub event_logits: Vec<f32>, // [9]
}

pub struct HamTrendModel {
    pub cfg: HamTrendConfig,
    patch_in0: Linear,
    patch_in1: LayerNorm,
    patch_in3: Linear,
    pos_emb: Vec<f32>,
    blocks: Vec<TransformerBlock>,
    norm: LayerNorm,
    bnd_in: Conv1d,
    bnd_convs: Vec<Conv1d>,
    bnd_lns: Vec<LayerNorm>,
    fuse0: Linear,
    fuse1: LayerNorm,
    fuse3: Linear,
    q21_raw: Linear,
    bp_coh_raw: Linear,
    aux5_q7_raw: Linear,
    event_head: Linear,
}

impl HamTrendModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (cfg, mut t) = Tensors::parse::<HamTrendConfig>(bytes, b"SWH2")?;
        let d = cfg.d_model;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(TransformerBlock::load(&mut t, &format!("blocks.{i}"), d, cfg.n_heads)?);
        }
        let mut bnd_convs = Vec::with_capacity(5);
        let mut bnd_lns = Vec::with_capacity(5);
        for i in 0..5 {
            bnd_convs.push(Conv1d::load(&mut t, &format!("bnd_convs.{i}"))?);
            bnd_lns.push(LayerNorm::load(&mut t, &format!("bnd_lns.{i}"))?);
        }
        Ok(HamTrendModel {
            patch_in0: Linear::load(&mut t, "patch_in.0")?,
            patch_in1: LayerNorm::load(&mut t, "patch_in.1")?,
            patch_in3: Linear::load(&mut t, "patch_in.3")?,
            pos_emb: t.vec("pos_emb")?,
            blocks,
            norm: LayerNorm::load(&mut t, "norm")?,
            bnd_in: Conv1d::load(&mut t, "bnd_in")?,
            bnd_convs,
            bnd_lns,
            fuse0: Linear::load(&mut t, "fuse.0")?,
            fuse1: LayerNorm::load(&mut t, "fuse.1")?,
            fuse3: Linear::load(&mut t, "fuse.3")?,
            q21_raw: Linear::load(&mut t, "q21_raw")?,
            bp_coh_raw: Linear::load(&mut t, "bp_coh_raw")?,
            aux5_q7_raw: Linear::load(&mut t, "aux5_q7_raw")?,
            event_head: Linear::load(&mut t, "event_head")?,
            cfg,
        })
    }

    /// Forward pass matching `SwinusHAMEdgeModel.forward_onnx_tensors`.
    /// `x24` is channel-major `[24, L]` (NaN for missing/masked).
    pub fn forward(
        &self,
        x24: &[f32],
        mod_vec: &[f32; 5],
        anchors8: &[f32; 8],
        mode_cuff: f32,
        dt_cuff: f32,
    ) -> HamTrendOut {
        let l = self.cfg.ctx_len;
        let h = self.cfg.hor_len;
        let d = self.cfg.d_model;
        let p = self.cfg.patch_len;
        debug_assert_eq!(x24.len(), N_HAM_CH * l);

        // 1. Causal anchor & scale over recent min(180, L) steps
        let rec_len = 180usize.min(l);
        let rec_off = l - rec_len;
        let mut anc24 = [0f32; N_HAM_CH];
        let mut sd24 = [1f32; N_HAM_CH];
        let mut lo_v = [1.0f32; N_HAM_CH];
        let mut hi_v = [120.0f32; N_HAM_CH];
        for (k, &ci) in HAM_TGT_IDX.iter().enumerate() {
            lo_v[ci] = TGT_MIN_SC[k];
            hi_v[ci] = TGT_MAX_SC[k];
        }
        lo_v[19] = 0.02;
        hi_v[19] = 0.50;
        lo_v[20] = 0.10;
        hi_v[20] = 5.0;

        for c in 0..N_HAM_CH {
            let row = &x24[c * l..c * l + l];
            let mut sum = 0f32;
            let mut cnt = 0f32;
            for &v in &row[rec_off..] {
                if v.is_finite() {
                    sum += v;
                    cnt += 1.0;
                }
            }
            anc24[c] = sum / cnt.max(1.0);
        }
        anc24[0] = anchors8[0];
        anc24[1] = anchors8[6];
        anc24[2] = anchors8[7];
        anc24[3] = anchors8[1];
        anc24[17] = anchors8[4];
        anc24[21] = anchors8[3];
        anc24[22] = anchors8[2];
        anc24[23] = anchors8[5];

        for c in 0..N_HAM_CH {
            let row = &x24[c * l..c * l + l];
            let mut sq = 0f32;
            let mut cnt = 0f32;
            for &v in &row[rec_off..] {
                if v.is_finite() {
                    let df = v - anc24[c];
                    sq += df * df;
                    cnt += 1.0;
                }
            }
            let sd = (sq / cnt.max(1.0) + 1e-4).sqrt();
            sd24[c] = sd.min(hi_v[c]).max(lo_v[c]);
        }
        let mut tgt_sc6 = [0f32; 6];
        for (k, &ci) in HAM_TGT_IDX.iter().enumerate() {
            tgt_sc6[k] = sd24[ci];
        }
        let sc_map = tgt_sc6[0];

        // 2. Local arcsinh transform + obs mask
        let mut x_loc = vec![0f32; N_HAM_CH * l];
        let mut obs_f = vec![0f32; N_HAM_CH * l];
        for c in 0..N_HAM_CH {
            let inv_sd = 1.0 / sd24[c];
            let anc = anc24[c];
            for t in 0..l {
                let v = x24[c * l + t];
                if v.is_finite() {
                    let u = ((v - anc) * inv_sd).clamp(-250.0, 250.0);
                    x_loc[c * l + t] = asinh_onnx(u).clamp(-6.0, 6.0);
                    obs_f[c * l + t] = 1.0;
                }
            }
        }

        // 3. Stream 1: Patch Transformer
        let pad_l = (p - (l % p)) % p;
        let l_pad = l + pad_l;
        let n_p = l_pad / p;
        let p_in_dim = 2 * N_HAM_CH * p + 7;
        let dt_feat = (1.0 + dt_cuff.max(0.0)).ln() / 5.0;
        let mut p_buf = vec![0f32; p_in_dim];
        let mut h_tmp = vec![0f32; d];
        let mut tok = vec![0f32; n_p * d];

        for ni in 0..n_p {
            let mut idx = 0usize;
            for c in 0..N_HAM_CH {
                for j in 0..p {
                    let tp = ni * p + j;
                    p_buf[idx] = if tp < pad_l { 0.0 } else { x_loc[c * l + (tp - pad_l)] };
                    idx += 1;
                }
            }
            for c in 0..N_HAM_CH {
                for j in 0..p {
                    let tp = ni * p + j;
                    p_buf[idx] = if tp < pad_l { 0.0 } else { obs_f[c * l + (tp - pad_l)] };
                    idx += 1;
                }
            }
            for k in 0..5 {
                p_buf[idx] = mod_vec[k];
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

        // 4. Stream 2: Lossless Causal Dilated Boundary Conv (time-major [rl, 79])
        let rl = self.cfg.recent_len.min(l);
        let b_off = l - rl;
        let bx_c = 3 * N_HAM_CH + 7;
        let mut bx = vec![0f32; rl * bx_c];
        for t in 0..rl {
            let row = &mut bx[t * bx_c..(t + 1) * bx_c];
            let ts = b_off + t;
            for c in 0..N_HAM_CH {
                let xv = x_loc[c * l + ts];
                let ov = obs_f[c * l + ts];
                row[c] = xv;
                row[N_HAM_CH + c] = ov;
                row[2 * N_HAM_CH + c] = if t > 0 {
                    (xv - x_loc[c * l + ts - 1]) * ov * obs_f[c * l + ts - 1]
                } else {
                    0.0
                };
            }
            for k in 0..5 {
                row[3 * N_HAM_CH + k] = mod_vec[k];
            }
            row[3 * N_HAM_CH + 5] = mode_cuff;
            row[3 * N_HAM_CH + 6] = dt_feat;
        }
        let mut bh = vec![0f32; rl * d];
        self.bnd_in.apply_time_major(&bx, rl, 0, 0, 1, 1, &mut bh);
        let mut hn = vec![0f32; rl * d];
        for (idx_c, (&dil, (conv, ln))) in DILATIONS.iter().zip(self.bnd_convs.iter().zip(&self.bnd_lns)).enumerate() {
            let _ = idx_c;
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

        // 5. Fusion MLP
        let mut f_in = Vec::with_capacity(2 * d + 7);
        f_in.extend_from_slice(&g_tok);
        f_in.extend_from_slice(b_last);
        f_in.extend_from_slice(mod_vec);
        f_in.push(mode_cuff);
        f_in.push(sc_map.ln());

        let d2 = 2 * d;
        let mut f_h = vec![0f32; d2];
        self.fuse0.apply(&f_in, &mut f_h);
        self.fuse1.apply_inplace(&mut f_h);
        for v in f_h.iter_mut() {
            *v = gelu(*v);
        }
        let mut fused = vec![0f32; d2];
        self.fuse3.apply(&f_h, &mut fused);
        for v in fused.iter_mut() {
            *v = gelu(*v);
        }

        // 6. Non-crossing MAP q21 + Coherent SBP > MAP > DBP
        let mut rq21 = vec![0f32; h * 21];
        self.q21_raw.apply(&fused, &mut rq21);
        let last_map = anchors8[0];
        let mut map_q21 = vec![0f32; h * 21];
        let mut map_min = f32::INFINITY;
        for t in 0..h {
            let mut acc = rq21[t * 21];
            map_q21[t * 21] = (last_map + sc_map * acc).clamp(TGT_LO[0], TGT_HI[0]);
            for q in 1..21 {
                acc += softplus(rq21[t * 21 + q] - 1.5) * 0.25;
                map_q21[t * 21 + q] = (last_map + sc_map * acc).clamp(TGT_LO[0], TGT_HI[0]);
            }
            let med = map_q21[t * 21 + 10];
            if med < map_min {
                map_min = med;
            }
        }

        let mut coh_d = vec![0f32; h * 2];
        self.bp_coh_raw.apply(&fused, &mut coh_d);
        let up_base = (anchors8[6] - last_map).clamp(10.0, 120.0).ln();
        let dn_base = (last_map - anchors8[7]).clamp(8.0, 80.0).ln();
        let mut sbp_med = vec![0f32; h];
        let mut dbp_med = vec![0f32; h];
        for t in 0..h {
            let mm = map_q21[t * 21 + 10];
            sbp_med[t] = mm + (up_base + coh_d[t * 2] * 0.4).clamp(5.0f32.ln(), 160.0f32.ln()).exp();
            dbp_med[t] = mm - (dn_base + coh_d[t * 2 + 1] * 0.4).clamp(4.0f32.ln(), 100.0f32.ln()).exp();
        }

        // 7. Non-crossing 5 auxiliary targets [HR, ST, QRS, RMSSD, PTT] x 7 quantiles
        let mut rq5 = vec![0f32; h * 5 * 7];
        self.aux5_q7_raw.apply(&fused, &mut rq5);
        let mut hr_q7 = vec![0f32; h * 7];
        let mut ecg_q7 = vec![0f32; h * 4 * 7];
        let mut hr_max = f32::NEG_INFINITY;
        let mut hr_min = f32::INFINITY;
        let mut st_max_dev = 0f32;
        for t in 0..h {
            for k in 0..5 {
                let anc = anchors8[1 + k];
                let sc = tgt_sc6[1 + k];
                let lo = TGT_LO[1 + k];
                let hi = TGT_HI[1 + k];
                let base = (t * 5 + k) * 7;
                let mut acc = rq5[base];
                for q in 0..7 {
                    if q > 0 {
                        acc += softplus(rq5[base + q] - 1.2) * 0.35;
                    }
                    let val = (anc + sc * acc).clamp(lo, hi);
                    if k == 0 {
                        hr_q7[t * 7 + q] = val;
                    } else {
                        ecg_q7[(t * 4 + (k - 1)) * 7 + q] = val;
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
        }

        // 8. 9 CDF-anchored clinical deterioration logits!
        let mut ev_in = Vec::with_capacity(d2 + 12);
        ev_in.extend_from_slice(&fused);
        ev_in.push((last_map - 65.0) / 10.0);
        ev_in.push((last_map - 60.0) / 10.0);
        ev_in.push(sc_map / 10.0);
        ev_in.push((map_min - last_map) / 10.0);
        ev_in.push((hr_max - 110.0) / 15.0);
        ev_in.push((50.0 - hr_min) / 15.0);
        ev_in.push((st_max_dev - 0.10) / 0.10);
        ev_in.extend_from_slice(mod_vec);

        let mut ev_res = vec![0f32; 9];
        self.event_head.apply(&ev_in, &mut ev_res);

        let priors = cdf_event_priors(&map_q21, &hr_q7, &ecg_q7, anchors8[2], h);
        let mut event_logits = vec![0f32; 9];
        for i in 0..9 {
            event_logits[i] = priors[i] + ev_res[i];
        }

        HamTrendOut { map_q21, sbp_med, dbp_med, hr_q7, ecg_q7, event_logits }
    }
}

pub(crate) fn cdf_event_priors(map_q21: &[f32], hr_q7: &[f32], ecg_q7: &[f32], st_base: f32, h: usize) -> [f32; 9] {
    let h_s = 30usize.min(h);
    let h_m = 90usize.min(h);
    let mut out = [0f32; 9];
    let mut idx = 0usize;
    for thr in [65.0f32, 60.0f32] {
        let mut p_t = vec![0f32; h];
        for t in 0..h {
            let mut s = 0f32;
            for q in 0..21 {
                s += sigmoid((thr - map_q21[t * 21 + q]) / 1.5);
            }
            p_t[t] = s / 21.0;
        }
        for h_end in [h_s, h_m, h] {
            let mut pm = 0f32;
            for &v in &p_t[..h_end] {
                if v > pm {
                    pm = v;
                }
            }
            let pc = pm.clamp(0.005, 0.995);
            out[idx] = (pc / (1.0 - pc)).ln();
            idx += 1;
        }
    }
    let mut pt = 0f32;
    let mut pb = 0f32;
    let mut ps = 0f32;
    for t in 0..h {
        let mut st_t = 0f32;
        let mut sb_t = 0f32;
        let mut ss_t = 0f32;
        for q in 0..7 {
            let hv = hr_q7[t * 7 + q];
            st_t += sigmoid((hv - 110.0) / 2.5);
            sb_t += sigmoid((50.0 - hv) / 2.0);
            let sv = ecg_q7[(t * 4) * 7 + q];
            ss_t += sigmoid(((sv - st_base).abs() - 0.10) / 0.025);
        }
        pt = pt.max(st_t / 7.0);
        pb = pb.max(sb_t / 7.0);
        ps = ps.max(ss_t / 7.0);
    }
    let pt = pt.clamp(0.005, 0.995);
    let pb = pb.clamp(0.005, 0.995);
    let ps = ps.clamp(0.005, 0.995);
    out[6] = (pt / (1.0 - pt)).ln();
    out[7] = (pb / (1.0 - pb)).ln();
    out[8] = (ps / (1.0 - ps)).ln();
    out
}
