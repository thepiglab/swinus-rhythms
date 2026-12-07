//! Pure-Rust inference for `SwinusHAMWav14LModel` (`SWW1` binary format).
//! Exact 1-to-1 mirror of `SwinusHAMWav14LModel.forward_onnx_tensors` in `swinus_ham_wav.py`:
//! 14-Channel Universal `12-Lead ECG [I..V6] + PPG + ABP` (125 Hz) Waveform Forecaster + Coherent Vitals!

use crate::ops::{gelu, softmax_inplace, softplus, Conv1d, LayerNorm, Linear, Tensors, TransformerBlock};
use serde::Deserialize;

pub const N_WAV_CH: usize = 14;

#[derive(Deserialize, Clone, Debug)]
pub struct HamWav14Config {
    pub name: String,
    pub ctx_n: usize,
    pub hor_n: usize,
    pub patch_len: usize,
    pub d_model: usize,
    pub depth: usize,
    pub n_heads: usize,
}

pub struct HamWav14Out {
    pub fut_wav_q3: Vec<f32>, // [14 * hor_n * 3] = (q10, q50, q90)
    pub map_q3: Vec<f32>,     // [hor_s * 3]
    pub sbp_med: Vec<f32>,    // [hor_s]
    pub dbp_med: Vec<f32>,    // [hor_s]
    pub hr_q3: Vec<f32>,      // [hor_s * 3]
}

pub struct HamWav14Model {
    pub cfg: HamWav14Config,
    stem_c5: Conv1d,
    stem_c11: Conv1d,
    stem_ln: LayerNorm,
    stem_stride: Conv1d,
    cov_proj: Linear,
    pos_emb: Vec<f32>,
    enc_blocks: Vec<TransformerBlock>,
    enc_norm: LayerNorm,
    fut_queries: Vec<f32>,
    dec_q: Linear,
    dec_kv: Linear,
    dec_out: Linear,
    dec_blocks: Vec<TransformerBlock>,
    dec_norm: LayerNorm,
    wav_patch_head: Linear,
    wav_ref0: Conv1d,
    wav_ref2: Conv1d,
    vit_head0: Linear,
    vit_head2: Linear,
}

impl HamWav14Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (cfg, mut t) = Tensors::parse::<HamWav14Config>(bytes, b"SWW1")?;
        let d = cfg.d_model;
        let nh = cfg.n_heads;
        let mut enc_blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            enc_blocks.push(TransformerBlock::load(&mut t, &format!("enc_blocks.{i}"), d, nh)?);
        }
        let n_dec = (cfg.depth / 3).max(2);
        let mut dec_blocks = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            dec_blocks.push(TransformerBlock::load(&mut t, &format!("dec_blocks.{i}"), d, nh)?);
        }
        Ok(HamWav14Model {
            stem_c5: Conv1d::load(&mut t, "stem_c5")?,
            stem_c11: Conv1d::load(&mut t, "stem_c11")?,
            stem_ln: LayerNorm::load(&mut t, "stem_ln")?,
            stem_stride: Conv1d::load(&mut t, "stem_stride")?,
            cov_proj: Linear::load(&mut t, "cov_proj")?,
            pos_emb: t.vec("pos_emb")?,
            enc_blocks,
            enc_norm: LayerNorm::load(&mut t, "enc_norm")?,
            fut_queries: t.vec("fut_queries")?,
            dec_q: Linear::load(&mut t, "dec_q")?,
            dec_kv: Linear::load(&mut t, "dec_kv")?,
            dec_out: Linear::load(&mut t, "dec_out")?,
            dec_blocks,
            dec_norm: LayerNorm::load(&mut t, "dec_norm")?,
            wav_patch_head: Linear::load(&mut t, "wav_patch_head")?,
            wav_ref0: Conv1d::load(&mut t, "wav_refine.0")?,
            wav_ref2: Conv1d::load(&mut t, "wav_refine.2")?,
            vit_head0: Linear::load(&mut t, "vit_head.0")?,
            vit_head2: Linear::load(&mut t, "vit_head.2")?,
            cfg,
        })
    }

    /// Forward matching `SwinusHAMWav14LModel.forward_onnx_tensors`.
    /// `ctx_wav`, `ctx_obs`: channel-major `[14, ctx_n]`; `slow_cov`, `slow_obs`: `[7, ctx_s]`.
    pub fn forward(
        &self,
        ctx_wav: &[f32],
        ctx_obs: &[f32],
        slow_cov: &[f32],
        slow_obs: &[f32],
        mod_present: &[f32; N_WAV_CH],
        anc_vec: &[f32; 5],
    ) -> HamWav14Out {
        let ctx_n = self.cfg.ctx_n;
        let hor_n = self.cfg.hor_n;
        let pl = self.cfg.patch_len;
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let dh = d / nh;
        let n_ctx_p = ctx_n / pl;
        let n_hor_p = hor_n / pl;
        let ctx_s = ctx_n / 125;
        let hor_s = hor_n / 125;

        // 1. Time-major [ctx_n, 28] input -> dual causal stems -> LayerNorm(96) -> strided patch Conv1d
        let mut x_tm = vec![0f32; ctx_n * (2 * N_WAV_CH)];
        for t in 0..ctx_n {
            let row = &mut x_tm[t * 2 * N_WAV_CH..(t + 1) * 2 * N_WAV_CH];
            for c in 0..N_WAV_CH {
                row[c] = ctx_wav[c * ctx_n + t];
                row[N_WAV_CH + c] = ctx_obs[c * ctx_n + t];
            }
        }
        let cs = self.stem_c5.c_out;
        let mut h5 = vec![0f32; ctx_n * cs];
        let mut h11 = vec![0f32; ctx_n * cs];
        self.stem_c5.apply_time_major(&x_tm, ctx_n, 4, 0, 1, 1, &mut h5);
        self.stem_c11.apply_time_major(&x_tm, ctx_n, 10, 0, 1, 1, &mut h11);

        let mut hs = vec![0f32; ctx_n * 2 * cs];
        for t in 0..ctx_n {
            let row = &mut hs[t * 2 * cs..(t + 1) * 2 * cs];
            for i in 0..cs {
                row[i] = gelu(h5[t * cs + i]);
                row[cs + i] = gelu(h11[t * cs + i]);
            }
            self.stem_ln.apply_inplace(row);
        }

        let mut tok = vec![0f32; n_ctx_p * d];
        self.stem_stride.apply_time_major(&hs, ctx_n, 0, 0, 1, pl, &mut tok);

        // 2. Fuse slow clinical covariates + 14-bit presence + 5 anchor meta + pos_emb
        let anc_norm = [
            (anc_vec[0] - 80.0) / 25.0,
            (anc_vec[1] - 120.0) / 30.0,
            (anc_vec[2] - 65.0) / 20.0,
            (anc_vec[3] - 75.0) / 20.0,
            anc_vec[4],
        ];
        let mut c_in = [0f32; 14 + N_WAV_CH + 5];
        let mut c_out = vec![0f32; d];
        for p_idx in 0..n_ctx_p {
            let sec = p_idx / 5;
            for k in 0..7 {
                c_in[k] = slow_cov[k * ctx_s + sec];
                c_in[7 + k] = slow_obs[k * ctx_s + sec];
            }
            for k in 0..N_WAV_CH {
                c_in[14 + k] = mod_present[k];
            }
            for k in 0..5 {
                c_in[14 + N_WAV_CH + k] = anc_norm[k];
            }
            self.cov_proj.apply(&c_in, &mut c_out);
            let row = &mut tok[p_idx * d..(p_idx + 1) * d];
            let pe = &self.pos_emb[p_idx * d..(p_idx + 1) * d];
            for i in 0..d {
                row[i] += c_out[i] + pe[i];
            }
        }

        // 3. Encoder Transformer
        for blk in &self.enc_blocks {
            blk.forward_inplace(&mut tok, n_ctx_p);
        }
        for p_idx in 0..n_ctx_p {
            self.enc_norm.apply_inplace(&mut tok[p_idx * d..(p_idx + 1) * d]);
        }
        let mem = tok;

        // 4. Decoder cross-attention: 30 future queries -> 120 memory tokens
        let mut fq = vec![0f32; n_hor_p * d];
        let last_mem = &mem[(n_ctx_p - 1) * d..n_ctx_p * d];
        for t in 0..n_hor_p {
            for i in 0..d {
                fq[t * d + i] = self.fut_queries[t * d + i] + last_mem[i];
            }
        }
        let mut q_all = vec![0f32; n_hor_p * d];
        for t in 0..n_hor_p {
            self.dec_q.apply(&fq[t * d..(t + 1) * d], &mut q_all[t * d..(t + 1) * d]);
        }
        let mut kv_all = vec![0f32; n_ctx_p * 2 * d];
        for t in 0..n_ctx_p {
            self.dec_kv.apply(&mem[t * d..(t + 1) * d], &mut kv_all[t * 2 * d..(t + 1) * 2 * d]);
        }

        let scale = 1.0 / (dh as f32).sqrt();
        let mut xattn = vec![0f32; n_hor_p * d];
        let mut scores = vec![0f32; n_ctx_p];
        for head in 0..nh {
            let h_off = head * dh;
            for tq in 0..n_hor_p {
                let q = &q_all[tq * d + h_off..tq * d + h_off + dh];
                for tk in 0..n_ctx_p {
                    let k = &kv_all[tk * 2 * d + h_off..tk * 2 * d + h_off + dh];
                    let mut dot = 0f32;
                    for i in 0..dh {
                        dot += q[i] * k[i];
                    }
                    scores[tk] = dot * scale;
                }
                softmax_inplace(&mut scores);
                let out_s = &mut xattn[tq * d + h_off..tq * d + h_off + dh];
                for tk in 0..n_ctx_p {
                    let w = scores[tk];
                    let v = &kv_all[tk * 2 * d + d + h_off..tk * 2 * d + d + h_off + dh];
                    for i in 0..dh {
                        out_s[i] += w * v[i];
                    }
                }
            }
        }
        let mut h_dec = fq;
        let mut tmp = vec![0f32; d];
        for t in 0..n_hor_p {
            self.dec_out.apply(&xattn[t * d..(t + 1) * d], &mut tmp);
            let row = &mut h_dec[t * d..(t + 1) * d];
            for i in 0..d {
                row[i] += tmp[i];
            }
        }
        for blk in &self.dec_blocks {
            blk.forward_inplace(&mut h_dec, n_hor_p);
        }
        for t in 0..n_hor_p {
            self.dec_norm.apply_inplace(&mut h_dec[t * d..(t + 1) * d]);
        }

        // 5. Seam-free 14-ch waveform head + residual Conv1d refiner
        let c42 = N_WAV_CH * 3;
        let mut w_tm = vec![0f32; hor_n * c42];
        let mut wp = vec![0f32; c42 * pl];
        for p_idx in 0..n_hor_p {
            self.wav_patch_head.apply(&h_dec[p_idx * d..(p_idx + 1) * d], &mut wp);
            for ch in 0..c42 {
                for j in 0..pl {
                    w_tm[(p_idx * pl + j) * c42 + ch] = wp[ch * pl + j];
                }
            }
        }
        let mut ref_mid = vec![0f32; hor_n * self.wav_ref0.c_out];
        self.wav_ref0.apply_time_major(&w_tm, hor_n, 3, 3, 1, 1, &mut ref_mid);
        for v in ref_mid.iter_mut() {
            *v = gelu(*v);
        }
        let mut ref_out = vec![0f32; hor_n * c42];
        self.wav_ref2.apply_time_major(&ref_mid, hor_n, 2, 2, 1, 1, &mut ref_out);
        for i in 0..w_tm.len() {
            w_tm[i] += ref_out[i];
        }

        // Pack non-crossing [14, hor_n, 3] = (q10, q50, q90)
        let mut fut_wav_q3 = vec![0f32; N_WAV_CH * hor_n * 3];
        for c in 0..N_WAV_CH {
            for t in 0..hor_n {
                let w0 = w_tm[t * c42 + c * 3];
                let w1 = w_tm[t * c42 + c * 3 + 1];
                let w2 = w_tm[t * c42 + c * 3 + 2];
                let lo = w1 - softplus(w0 - 1.0);
                let hi = w1 + softplus(w2 - 1.0);
                let idx = (c * hor_n + t) * 3;
                fut_wav_q3[idx] = lo;
                fut_wav_q3[idx + 1] = w1;
                fut_wav_q3[idx + 2] = hi;
            }
        }

        // 6. Coherent per-second vitals [hor_s]
        let anc_map = anc_vec[0];
        let anc_up = (anc_vec[1] - anc_map).clamp(10.0, 120.0).ln();
        let anc_dn = (anc_map - anc_vec[2]).clamp(8.0, 80.0).ln();
        let anc_hr = anc_vec[3].clamp(30.0, 220.0);

        let mut map_q3 = vec![0f32; hor_s * 3];
        let mut sbp_med = vec![0f32; hor_s];
        let mut dbp_med = vec![0f32; hor_s];
        let mut hr_q3 = vec![0f32; hor_s * 3];
        let mut sec_h = vec![0f32; d];
        let mut vh_mid = vec![0f32; self.vit_head0.n_out];
        let mut vh = [0f32; 8];
        for s in 0..hor_s {
            sec_h.fill(0.0);
            for k in 0..5 {
                let row = &h_dec[(s * 5 + k) * d..(s * 5 + k + 1) * d];
                for i in 0..d {
                    sec_h[i] += row[i] * 0.2;
                }
            }
            self.vit_head0.apply(&sec_h, &mut vh_mid);
            for v in vh_mid.iter_mut() {
                *v = gelu(*v);
            }
            self.vit_head2.apply(&vh_mid, &mut vh);
            let mm = anc_map + vh[1] * 15.0;
            map_q3[s * 3] = mm - softplus(vh[0]) * 8.0;
            map_q3[s * 3 + 1] = mm;
            map_q3[s * 3 + 2] = mm + softplus(vh[2]) * 8.0;
            sbp_med[s] = mm + (anc_up + vh[3] * 0.4).clamp(5.0f32.ln(), 160.0f32.ln()).exp();
            dbp_med[s] = mm - (anc_dn + vh[4] * 0.4).clamp(4.0f32.ln(), 100.0f32.ln()).exp();
            let hm = (anc_hr + vh[6] * 15.0).clamp(25.0, 240.0);
            hr_q3[s * 3] = (hm - softplus(vh[5]) * 6.0).clamp(20.0, 240.0);
            hr_q3[s * 3 + 1] = hm;
            hr_q3[s * 3 + 2] = (hm + softplus(vh[7]) * 6.0).clamp(25.0, 260.0);
        }

        HamWav14Out { fut_wav_q3, map_q3, sbp_med, dbp_med, hr_q3 }
    }
}
