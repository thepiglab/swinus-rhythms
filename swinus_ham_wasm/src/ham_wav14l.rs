//! Pure-Rust inference for `SwinusHAMWav14LModel` v2/v3 (`SWW2` / `SWW3` binary formats).
//! Exact 1-to-1 mirror of `SwinusHAMWav14LModel.forward_onnx_tensors` in `swinus_ham_wav.py`:
//! 14-Channel Universal `12-Lead ECG [I..V6] + PPG + ABP` (125 Hz) Waveform Forecaster
//! with strictly causal autocorrelation beat-phase extrapolation (integer-lag v2 `SWW2` or
//! mean-centered QRS-derivative parabolic sub-sample lag + Fourier phase harmonics v3 `SWW3`),
//! 2-layer cross-attention decoder, 110-sample dilated cross-channel refiner, and coherent vitals!

use crate::ops::{gelu, sigmoid, softmax_inplace, softplus, Conv1d, LayerNorm, Linear, Tensors, TransformerBlock};
use serde::Deserialize;
use std::f32::consts::PI;

pub const N_WAV_CH: usize = 14;
const LAG_MIN_V2: usize = 44;
const LAG_MAX_V2: usize = 175;
const LAG_MIN_V3: usize = 38;
const LAG_MAX_V3: usize = 185;
const AC_WIN: usize = 280;

fn default_prior_v2() -> String {
    "v2".to_string()
}

#[derive(Deserialize, Clone, Debug)]
pub struct HamWav14Config {
    pub name: String,
    pub ctx_n: usize,
    pub hor_n: usize,
    pub patch_len: usize,
    pub d_model: usize,
    pub depth: usize,
    pub n_heads: usize,
    #[serde(default = "default_prior_v2")]
    pub prior_version: String,
}

pub struct HamWav14Out {
    pub fut_wav_q3: Vec<f32>, // [14 * hor_n * 3] = (q10, q50, q90)
    pub map_q3: Vec<f32>,     // [hor_s * 3]
    pub sbp_med: Vec<f32>,    // [hor_s]
    pub dbp_med: Vec<f32>,    // [hor_s]
    pub hr_q3: Vec<f32>,      // [hor_s * 3]
}

struct CrossAttnBlock {
    ln_q: LayerNorm,
    ln_kv: LayerNorm,
    q_proj: Linear,
    kv_proj: Linear,
    out_proj: Linear,
    self_blk: TransformerBlock,
    d_model: usize,
    n_heads: usize,
}

impl CrossAttnBlock {
    fn load(t: &mut Tensors, prefix: &str, d_model: usize, n_heads: usize) -> Result<Self, String> {
        Ok(CrossAttnBlock {
            ln_q: LayerNorm::load(t, &format!("{prefix}.ln_q"))?,
            ln_kv: LayerNorm::load(t, &format!("{prefix}.ln_kv"))?,
            q_proj: Linear::load(t, &format!("{prefix}.q_proj"))?,
            kv_proj: Linear::load(t, &format!("{prefix}.kv_proj"))?,
            out_proj: Linear::load(t, &format!("{prefix}.out_proj"))?,
            self_blk: TransformerBlock::load(t, &format!("{prefix}.self_blk"), d_model, n_heads)?,
            d_model,
            n_heads,
        })
    }

    fn forward_inplace(&self, x: &mut [f32], n_q: usize, mem: &[f32], n_m: usize) {
        let d = self.d_model;
        let nh = self.n_heads;
        let dh = d / nh;
        let scale = 1.0 / (dh as f32).sqrt();

        let mut q_all = vec![0f32; n_q * d];
        let mut h_q = vec![0f32; d];
        for t in 0..n_q {
            self.ln_q.apply(&x[t * d..(t + 1) * d], &mut h_q);
            self.q_proj.apply(&h_q, &mut q_all[t * d..(t + 1) * d]);
        }
        let mut kv_all = vec![0f32; n_m * 2 * d];
        let mut h_m = vec![0f32; d];
        for t in 0..n_m {
            self.ln_kv.apply(&mem[t * d..(t + 1) * d], &mut h_m);
            self.kv_proj.apply(&h_m, &mut kv_all[t * 2 * d..(t + 1) * 2 * d]);
        }

        let mut xattn = vec![0f32; n_q * d];
        let mut scores = vec![0f32; n_m];
        for head in 0..nh {
            let h_off = head * dh;
            for tq in 0..n_q {
                let q = &q_all[tq * d + h_off..tq * d + h_off + dh];
                for tk in 0..n_m {
                    let k = &kv_all[tk * 2 * d + h_off..tk * 2 * d + h_off + dh];
                    let mut dot = 0f32;
                    for i in 0..dh {
                        dot += q[i] * k[i];
                    }
                    scores[tk] = dot * scale;
                }
                softmax_inplace(&mut scores);
                let out_s = &mut xattn[tq * d + h_off..tq * d + h_off + dh];
                for tk in 0..n_m {
                    let w = scores[tk];
                    let v = &kv_all[tk * 2 * d + d + h_off..tk * 2 * d + d + h_off + dh];
                    for i in 0..dh {
                        out_s[i] += w * v[i];
                    }
                }
            }
        }
        let mut tmp = vec![0f32; d];
        for t in 0..n_q {
            self.out_proj.apply(&xattn[t * d..(t + 1) * d], &mut tmp);
            let row = &mut x[t * d..(t + 1) * d];
            for i in 0..d {
                row[i] += tmp[i];
            }
        }
        self.self_blk.forward_inplace(x, n_q);
    }
}

pub struct HamWav14Model {
    pub cfg: HamWav14Config,
    is_v3: bool,
    stem_c5: Conv1d,
    stem_c11: Conv1d,
    stem_ln: LayerNorm,
    stem_stride: Conv1d,
    cov_proj: Linear,
    pos_emb: Vec<f32>,
    enc_blocks: Vec<TransformerBlock>,
    enc_norm: LayerNorm,
    prior_stem: Conv1d,
    fut_queries: Vec<f32>,
    dec_xblocks: Vec<CrossAttnBlock>,
    dec_blocks: Vec<TransformerBlock>,
    dec_norm: LayerNorm,
    wav_patch_head: Linear,
    ref_in: Conv1d,
    ref_d3: Conv1d,
    ref_d9: Conv1d,
    ref_out: Conv1d,
    prior_gate_t: Vec<f32>,    // [14 * hor_n]
    prior_gate_conf: Vec<f32>, // [14]
    vit_head0: Linear,
    vit_head2: Linear,
}

impl HamWav14Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("truncated SWW binary".into());
        }
        let is_v3 = match &bytes[0..4] {
            b"SWW3" => true,
            b"SWW2" => false,
            _ => return Err("invalid binary magic (expected SWW2 or SWW3)".into()),
        };
        let magic = if is_v3 { b"SWW3" } else { b"SWW2" };
        let (cfg, mut t) = Tensors::parse::<HamWav14Config>(bytes, magic)?;
        let d = cfg.d_model;
        let nh = cfg.n_heads;
        let mut enc_blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            enc_blocks.push(TransformerBlock::load(&mut t, &format!("enc_blocks.{i}"), d, nh)?);
        }
        let mut dec_xblocks = Vec::with_capacity(2);
        for i in 0..2 {
            dec_xblocks.push(CrossAttnBlock::load(&mut t, &format!("dec_xblocks.{i}"), d, nh)?);
        }
        let n_dec = (cfg.depth / 4).max(1);
        let mut dec_blocks = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            dec_blocks.push(TransformerBlock::load(&mut t, &format!("dec_blocks.{i}"), d, nh)?);
        }
        Ok(HamWav14Model {
            is_v3,
            stem_c5: Conv1d::load(&mut t, "stem_c5")?,
            stem_c11: Conv1d::load(&mut t, "stem_c11")?,
            stem_ln: LayerNorm::load(&mut t, "stem_ln")?,
            stem_stride: Conv1d::load(&mut t, "stem_stride")?,
            cov_proj: Linear::load(&mut t, "cov_proj")?,
            pos_emb: t.vec("pos_emb")?,
            enc_blocks,
            enc_norm: LayerNorm::load(&mut t, "enc_norm")?,
            prior_stem: Conv1d::load(&mut t, "prior_stem")?,
            fut_queries: t.vec("fut_queries")?,
            dec_xblocks,
            dec_blocks,
            dec_norm: LayerNorm::load(&mut t, "dec_norm")?,
            wav_patch_head: Linear::load(&mut t, "wav_patch_head")?,
            ref_in: Conv1d::load(&mut t, "ref_in")?,
            ref_d3: Conv1d::load(&mut t, "ref_d3")?,
            ref_d9: Conv1d::load(&mut t, "ref_d9")?,
            ref_out: Conv1d::load(&mut t, "ref_out")?,
            prior_gate_t: t.vec("prior_gate_t")?,
            prior_gate_conf: t.vec("prior_gate_conf")?,
            vit_head0: Linear::load(&mut t, "vit_head.0")?,
            vit_head2: Linear::load(&mut t, "vit_head.2")?,
            cfg,
        })
    }

    /// Exact mirror of `SwinusHAMWav14LModel.causal_beat_extrapolate` (both v2 `SWW2` and v3 `SWW3`).
    fn causal_beat_extrapolate(&self, ctx_wav: &[f32], ctx_obs: &[f32]) -> (Vec<f32>, [f32; N_WAV_CH], [f32; 2], Vec<f32>) {
        let ctx_n = self.cfg.ctx_n;
        let hor_n = self.cfg.hor_n;
        let lag_min = if self.is_v3 { LAG_MIN_V3 } else { LAG_MIN_V2 };
        let lag_max = if self.is_v3 { LAG_MAX_V3 } else { LAG_MAX_V2 };
        let n_lags = lag_max - lag_min + 1;
        let tail_len = AC_WIN + lag_max;
        let t0 = ctx_n - tail_len;

        let mut ch_sw = [1.0f32; N_WAV_CH];
        ch_sw[12] = 0.8f32.sqrt();
        ch_sw[13] = 1.2f32.sqrt();

        // Build weighted causal tail [14 * tail_len]
        let mut tail = vec![0f32; N_WAV_CH * tail_len];
        if self.is_v3 {
            let mut sig = vec![0f32; tail_len];
            for c in 0..N_WAV_CH {
                let sw = ch_sw[c];
                let cb = c * ctx_n + t0;
                let mut msum = 0f32;
                let mut wsum = 0f32;
                for k in 0..tail_len {
                    let m = ctx_obs[cb + k];
                    msum += m;
                    wsum += ctx_wav[cb + k] * m;
                }
                let mu = wsum / msum.max(1.0);
                for k in 0..tail_len {
                    sig[k] = (ctx_wav[cb + k] - mu) * ctx_obs[cb + k];
                }
                if c < 12 {
                    for k in 0..tail_len {
                        let dsig = if k > 0 {
                            (sig[k] - sig[k - 1]) * ctx_obs[cb + k] * ctx_obs[cb + k - 1]
                        } else {
                            0.0
                        };
                        tail[c * tail_len + k] = (0.45 * sig[k] + 1.50 * dsig) * sw;
                    }
                } else {
                    for k in 0..tail_len {
                        tail[c * tail_len + k] = sig[k] * sw;
                    }
                }
            }
        } else {
            for c in 0..N_WAV_CH {
                let sw = ch_sw[c];
                for k in 0..tail_len {
                    let idx = c * ctx_n + t0 + k;
                    tail[c * tail_len + k] = ctx_wav[idx] * ctx_obs[idx] * sw;
                }
            }
        }

        let ref_off = tail_len - AC_WIN;
        let mut ref_e = 0f32;
        for c in 0..N_WAV_CH {
            let base = c * tail_len + ref_off;
            for k in 0..AC_WIN {
                let v = tail[base + k];
                ref_e += v * v;
            }
        }

        let mut r_ac_all = vec![0f32; n_lags];
        let mut best_i = 0usize;
        let mut best_r_eff = f32::NEG_INFINITY;
        for li in 0..n_lags {
            let lag = lag_min + li;
            let shf_off = ref_off - lag;
            let mut dot = 0f32;
            let mut shf_e = 0f32;
            for c in 0..N_WAV_CH {
                let rb = c * tail_len + ref_off;
                let sb = c * tail_len + shf_off;
                for k in 0..AC_WIN {
                    let rv = tail[rb + k];
                    let sv = tail[sb + k];
                    dot += rv * sv;
                    shf_e += sv * sv;
                }
            }
            let denom = (ref_e * shf_e).sqrt().max(1e-5);
            let r_ac = dot / denom;
            r_ac_all[li] = r_ac;
            let r_eff = r_ac - 0.0005 * (li as f32);
            if r_eff > best_r_eff {
                best_r_eff = r_eff;
                best_i = li;
            }
        }

        let best_lag = lag_min + best_i;
        let conf = if ref_e > 1e-2 { r_ac_all[best_i].clamp(0.0, 1.0) } else { 0.0 };
        let conf_ok = if conf > 0.12 { 1.0 } else { 0.0 };
        let mut prior_valid = [0f32; N_WAV_CH];
        let mut prior_wav = vec![0f32; N_WAV_CH * hor_n];

        if self.is_v3 {
            let delta = if best_i > 0 && best_i + 1 < n_lags {
                let rm = r_ac_all[best_i - 1];
                let r0 = r_ac_all[best_i];
                let rp = r_ac_all[best_i + 1];
                let p_den = rm - 2.0 * r0 + rp;
                if p_den < -1e-6 {
                    (0.5 * (rm - rp) / p_den).clamp(-0.5, 0.5)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let l_f = (best_lag as f32) + delta;
            let max_pos = (ctx_n - 1) as f32 - 1e-4;

            for c in 0..N_WAV_CH {
                let mut obs_sum = 0f32;
                for k in (ctx_n - 350)..ctx_n {
                    obs_sum += ctx_obs[c * ctx_n + k];
                }
                let pv = if (obs_sum / 350.0) > 0.50 { conf_ok } else { 0.0 };
                prior_valid[c] = pv;
                if pv <= 0.0 {
                    continue;
                }
                let cb = c * ctx_n;
                for t in 0..hor_n {
                    let tf = t as f32;
                    let phase_f = tf - (tf / l_f).floor() * l_f;
                    let p1 = ((ctx_n as f32) - l_f + phase_f).clamp(0.0, max_pos);
                    let i10 = p1.floor() as usize;
                    let i11 = (i10 + 1).min(ctx_n - 1);
                    let f1 = p1 - (i10 as f32);
                    let v1 = (1.0 - f1) * ctx_wav[cb + i10] + f1 * ctx_wav[cb + i11];
                    let m1 = ctx_obs[cb + i10] * ctx_obs[cb + i11];

                    let p2 = ((ctx_n as f32) - 2.0 * l_f + phase_f).clamp(0.0, max_pos);
                    let i20 = p2.floor() as usize;
                    let i21 = (i20 + 1).min(ctx_n - 1);
                    let f2 = p2 - (i20 as f32);
                    let v2 = (1.0 - f2) * ctx_wav[cb + i20] + f2 * ctx_wav[cb + i21];
                    let m2 = ctx_obs[cb + i20] * ctx_obs[cb + i21];

                    let num = 0.70 * v1 * m1 + 0.30 * v2 * m2;
                    let den = 0.70 * m1 + 0.30 * m2;
                    prior_wav[c * hor_n + t] = if den > 0.10 { (num / den.max(1e-5)) * pv } else { 0.0 };
                }
            }
            let c_scale = conf * conf_ok;
            let mut phase_feat = vec![0f32; 4 * hor_n];
            for t in 0..hor_n {
                let ang = (2.0 * PI) * ((t as f32) / l_f);
                phase_feat[t] = ang.sin() * c_scale;
                phase_feat[hor_n + t] = ang.cos() * c_scale;
                phase_feat[2 * hor_n + t] = (2.0 * ang).sin() * c_scale;
                phase_feat[3 * hor_n + t] = (2.0 * ang).cos() * c_scale;
            }
            let beat_meta = [(l_f - 100.0) / 40.0, conf];
            (prior_wav, prior_valid, beat_meta, phase_feat)
        } else {
            for c in 0..N_WAV_CH {
                let mut obs_sum = 0f32;
                for k in (ctx_n - 350)..ctx_n {
                    obs_sum += ctx_obs[c * ctx_n + k];
                }
                let pv = if (obs_sum / 350.0) > 0.50 { conf_ok } else { 0.0 };
                prior_valid[c] = pv;
                if pv <= 0.0 {
                    continue;
                }
                for t in 0..hor_n {
                    let ph = t % best_lag;
                    let i1 = (ctx_n as isize - best_lag as isize + ph as isize).clamp(0, (ctx_n - 1) as isize) as usize;
                    let i2 = (ctx_n as isize - 2 * best_lag as isize + ph as isize).clamp(0, (ctx_n - 1) as isize) as usize;
                    let i3 = (ctx_n as isize - 3 * best_lag as isize + ph as isize).clamp(0, (ctx_n - 1) as isize) as usize;
                    let cb = c * ctx_n;
                    let (v1, m1) = (ctx_wav[cb + i1], ctx_obs[cb + i1]);
                    let (v2, m2) = (ctx_wav[cb + i2], ctx_obs[cb + i2]);
                    let (v3, m3) = (ctx_wav[cb + i3], ctx_obs[cb + i3]);
                    let num = 0.55 * v1 * m1 + 0.30 * v2 * m2 + 0.15 * v3 * m3;
                    let den = 0.55 * m1 + 0.30 * m2 + 0.15 * m3;
                    prior_wav[c * hor_n + t] = if den > 0.10 { (num / den.max(1e-5)) * pv } else { 0.0 };
                }
            }
            let beat_meta = [((best_lag as f32) - 100.0) / 40.0, conf];
            (prior_wav, prior_valid, beat_meta, Vec::new())
        }
    }

    /// Forward matching `SwinusHAMWav14LModel.forward_onnx_tensors` (v2/v3).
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
        let n_ctx_p = ctx_n / pl;
        let n_hor_p = hor_n / pl;
        let ctx_s = ctx_n / 125;
        let hor_s = hor_n / 125;

        let (prior_wav, prior_valid, beat_meta, phase_feat) = self.causal_beat_extrapolate(ctx_wav, ctx_obs);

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

        // 2. Fuse slow clinical covariates + 14-bit presence + 5 anchor meta + 2 beat meta + pos_emb
        let anc_norm = [
            (anc_vec[0] - 80.0) / 25.0,
            (anc_vec[1] - 120.0) / 30.0,
            (anc_vec[2] - 65.0) / 20.0,
            (anc_vec[3] - 75.0) / 20.0,
            anc_vec[4],
        ];
        let mut c_in = [0f32; 14 + N_WAV_CH + 7];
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
            c_in[14 + N_WAV_CH + 5] = beat_meta[0];
            c_in[14 + N_WAV_CH + 6] = beat_meta[1];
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

        // 4. Phase-locked prior stem (+ 4 causal Fourier phase harmonics in SWW3) + Cross/Self Decoder
        let n_ph = if self.is_v3 { 4 } else { 0 };
        let c_pr = 2 * N_WAV_CH + n_ph;
        let mut pr_tm = vec![0f32; hor_n * c_pr];
        for t in 0..hor_n {
            let row = &mut pr_tm[t * c_pr..(t + 1) * c_pr];
            for c in 0..N_WAV_CH {
                row[c] = prior_wav[c * hor_n + t];
                row[N_WAV_CH + c] = prior_valid[c];
            }
            for k in 0..n_ph {
                row[2 * N_WAV_CH + k] = phase_feat[k * hor_n + t];
            }
        }
        let mut prior_tok = vec![0f32; n_hor_p * d];
        self.prior_stem.apply_time_major(&pr_tm, hor_n, 0, 0, 1, pl, &mut prior_tok);

        let mut h_dec = vec![0f32; n_hor_p * d];
        let last_mem = &mem[(n_ctx_p - 1) * d..n_ctx_p * d];
        for t in 0..n_hor_p {
            for i in 0..d {
                h_dec[t * d + i] = self.fut_queries[t * d + i] + last_mem[i] + prior_tok[t * d + i];
            }
        }
        for xblk in &self.dec_xblocks {
            xblk.forward_inplace(&mut h_dec, n_hor_p, &mem, n_ctx_p);
        }
        for blk in &self.dec_blocks {
            blk.forward_inplace(&mut h_dec, n_hor_p);
        }
        for t in 0..n_hor_p {
            self.dec_norm.apply_inplace(&mut h_dec[t * d..(t + 1) * d]);
        }

        // 5. Seam-free 14-ch waveform head + 110-sample dilated cross-channel refiner
        let c42 = N_WAV_CH * 3;
        let c_ref_in = N_WAV_CH * 5 + n_ph;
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
        let mut ref_x = vec![0f32; hor_n * c_ref_in];
        for t in 0..hor_n {
            let dst = &mut ref_x[t * c_ref_in..(t + 1) * c_ref_in];
            dst[..c42].copy_from_slice(&w_tm[t * c42..(t + 1) * c42]);
            for c in 0..N_WAV_CH {
                dst[c42 + c] = prior_wav[c * hor_n + t];
                dst[c42 + N_WAV_CH + c] = prior_valid[c];
            }
            for k in 0..n_ph {
                dst[N_WAV_CH * 5 + k] = phase_feat[k * hor_n + t];
            }
        }
        let cref = self.ref_in.c_out;
        let mut hr = vec![0f32; hor_n * cref];
        self.ref_in.apply_time_major(&ref_x, hor_n, 3, 3, 1, 1, &mut hr);
        for v in hr.iter_mut() {
            *v = gelu(*v);
        }
        let mut htmp = vec![0f32; hor_n * cref];
        self.ref_d3.apply_time_major(&hr, hor_n, 9, 9, 3, 1, &mut htmp);
        for i in 0..hr.len() {
            hr[i] += gelu(htmp[i]);
        }
        self.ref_d9.apply_time_major(&hr, hor_n, 27, 27, 9, 1, &mut htmp);
        for i in 0..hr.len() {
            hr[i] += gelu(htmp[i]);
        }
        let mut ref_out = vec![0f32; hor_n * c42];
        self.ref_out.apply_time_major(&hr, hor_n, 2, 2, 1, 1, &mut ref_out);
        for i in 0..w_tm.len() {
            w_tm[i] += ref_out[i];
        }

        // Pack non-crossing [14, hor_n, 3] = (q10, q50, q90) with gated periodic skip!
        let mut fut_wav_q3 = vec![0f32; N_WAV_CH * hor_n * 3];
        let conf_shift = beat_meta[1] - 0.5;
        for c in 0..N_WAV_CH {
            let pv = prior_valid[c];
            let gc = self.prior_gate_conf[c] * conf_shift;
            for t in 0..hor_n {
                let w0 = w_tm[t * c42 + c * 3];
                let w1 = w_tm[t * c42 + c * 3 + 1];
                let w2 = w_tm[t * c42 + c * 3 + 2];
                let gate = sigmoid(self.prior_gate_t[c * hor_n + t] + gc) * pv;
                let med = gate * prior_wav[c * hor_n + t] + w1;
                let lo = med - softplus(w0 - 1.0);
                let hi = med + softplus(w2 - 1.0);
                let idx = (c * hor_n + t) * 3;
                fut_wav_q3[idx] = lo;
                fut_wav_q3[idx + 1] = med;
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
