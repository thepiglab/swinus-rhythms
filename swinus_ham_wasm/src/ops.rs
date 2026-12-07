//! Shared pure-Rust neural network primitives & FP16 binary loader for `swinus_ham_wasm`.

use serde::de::DeserializeOwned;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
struct TensorSpec {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

#[derive(Deserialize)]
struct Header<C> {
    config: C,
    tensors: Vec<TensorSpec>,
}

pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let shift = man.leading_zeros() - 21;
            let man = (man << shift) & 0x3ff;
            sign | ((113 - shift) << 23) | (man << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

pub struct Tensors(pub HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Tensors {
    pub fn parse<C: DeserializeOwned>(bytes: &[u8], magic: &[u8; 4]) -> Result<(C, Self), String> {
        if bytes.len() < 8 || &bytes[0..4] != magic {
            return Err(format!("invalid binary magic (expected {:?})", std::str::from_utf8(magic)));
        }
        let hlen = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        if bytes.len() < 8 + hlen {
            return Err("truncated header".into());
        }
        let hdr: Header<C> =
            serde_json::from_slice(&bytes[8..8 + hlen]).map_err(|e| format!("header json: {e}"))?;
        let base = 8 + hlen;
        let mut map = HashMap::with_capacity(hdr.tensors.len());
        for sp in hdr.tensors {
            let s = base + sp.offset;
            let e = s + sp.nbytes;
            if e > bytes.len() {
                return Err(format!("truncated tensor {}", sp.name));
            }
            let raw = &bytes[s..e];
            let vals: Vec<f32> = match sp.dtype.as_str() {
                "f16" => raw
                    .chunks_exact(2)
                    .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                "f32" => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                other => return Err(format!("unsupported dtype {other} for {}", sp.name)),
            };
            map.insert(sp.name, (sp.shape, vals));
        }
        Ok((hdr.config, Tensors(map)))
    }

    pub fn take(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        self.0.remove(name).ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn vec(&mut self, name: &str) -> Result<Vec<f32>, String> {
        Ok(self.take(name)?.1)
    }
}

/// Dense y = W x + b, stored transposed (`wt[i * n_out + o]`) for auto-vectorized axpy loops.
pub struct Linear {
    pub wt: Vec<f32>,
    pub b: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
}

impl Linear {
    pub fn from_rows(w: &[f32], n_out: usize, n_in: usize, b: Vec<f32>) -> Self {
        let mut wt = vec![0f32; n_in * n_out];
        for o in 0..n_out {
            for i in 0..n_in {
                wt[i * n_out + o] = w[o * n_in + i];
            }
        }
        Linear { wt, b, n_in, n_out }
    }

    pub fn load(t: &mut Tensors, prefix: &str) -> Result<Self, String> {
        let (shape, w) = t.take(&format!("{prefix}.weight"))?;
        let b = t.vec(&format!("{prefix}.bias"))?;
        Ok(Self::from_rows(&w, shape[0], shape[1], b))
    }

    #[inline]
    pub fn accumulate(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.n_in);
        let n = self.n_out;
        let y = &mut y[..n];
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let row = &self.wt[i * n..(i + 1) * n];
            for (yo, &w) in y.iter_mut().zip(row) {
                *yo += xi * w;
            }
        }
    }

    #[inline]
    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        y[..self.n_out].copy_from_slice(&self.b);
        self.accumulate(x, y);
    }
}

pub struct LayerNorm {
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

impl LayerNorm {
    pub fn load(t: &mut Tensors, prefix: &str) -> Result<Self, String> {
        Ok(LayerNorm {
            g: t.vec(&format!("{prefix}.weight"))?,
            b: t.vec(&format!("{prefix}.bias"))?,
        })
    }

    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..x.len() {
            y[i] = (x[i] - mean) * inv * self.g[i] + self.b[i];
        }
    }

    pub fn apply_inplace(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..x.len() {
            x[i] = (x[i] - mean) * inv * self.g[i] + self.b[i];
        }
    }
}

/// 1D Convolution over time-major `[T, C_in]` -> `[T_out, C_out]`, stored as `k` transposed matrices `[k][c_in * c_out]`.
pub struct Conv1d {
    pub w_k: Vec<Vec<f32>>, // len = kernel_size, each [c_in * c_out]
    pub b: Vec<f32>,
    pub c_in: usize,
    pub c_out: usize,
    pub k: usize,
}

impl Conv1d {
    pub fn load(t: &mut Tensors, prefix: &str) -> Result<Self, String> {
        let (shape, w) = t.take(&format!("{prefix}.weight"))?;
        let (c_out, c_in, k) = (shape[0], shape[1], shape[2]);
        let b = t.vec(&format!("{prefix}.bias"))?;
        let mut w_k = vec![vec![0f32; c_in * c_out]; k];
        for o in 0..c_out {
            for i in 0..c_in {
                for j in 0..k {
                    w_k[j][i * c_out + o] = w[(o * c_in + i) * k + j];
                }
            }
        }
        Ok(Conv1d { w_k, b, c_in, c_out, k })
    }

    /// Apply with arbitrary left padding, dilation, stride over time-major `x [t_in, c_in]` -> `y [t_out, c_out]`.
    pub fn apply_time_major(
        &self,
        x: &[f32],
        t_in: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        stride: usize,
        y: &mut [f32],
    ) {
        let span = (self.k - 1) * dilation + 1;
        let t_padded = t_in + pad_left + pad_right;
        let t_out = (t_padded - span) / stride + 1;
        debug_assert_eq!(y.len(), t_out * self.c_out);
        let co = self.c_out;
        let ci = self.c_in;
        for to in 0..t_out {
            let y_row = &mut y[to * co..(to + 1) * co];
            y_row.copy_from_slice(&self.b);
            let base = to * stride;
            for j in 0..self.k {
                let p = base + j * dilation;
                if p < pad_left || p >= pad_left + t_in {
                    continue;
                }
                let ti = p - pad_left;
                let x_row = &x[ti * ci..(ti + 1) * ci];
                let wk = &self.w_k[j];
                for (i, &xi) in x_row.iter().enumerate() {
                    if xi == 0.0 {
                        continue;
                    }
                    let w_row = &wk[i * co..(i + 1) * co];
                    for (yo, &wv) in y_row.iter_mut().zip(w_row) {
                        *yo += xi * wv;
                    }
                }
            }
        }
    }
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        libm::log1pf(libm::expf(x))
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x))
}

#[inline]
pub fn asinh_onnx(u: f32) -> f32 {
    let au = u.abs();
    let s = if u > 0.0 {
        1.0
    } else if u < 0.0 {
        -1.0
    } else {
        0.0
    };
    s * (au + (au * au + 1.0).sqrt()).ln()
}

pub fn softmax_inplace(v: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &x in v.iter() {
        if x > m {
            m = x;
        }
    }
    let mut s = 0f32;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        s += *x;
    }
    let inv = 1.0 / s.max(1e-12);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Standard Pre-LN Multi-Head Attention + GELU FFN block (`ffn.0` -> GELU -> `ffn.3`).
pub struct TransformerBlock {
    pub ln1: LayerNorm,
    pub qkv: Linear,
    pub proj: Linear,
    pub ln2: LayerNorm,
    pub ffn0: Linear,
    pub ffn3: Linear,
    pub n_heads: usize,
    pub d_head: usize,
    pub d_model: usize,
}

impl TransformerBlock {
    pub fn load(t: &mut Tensors, prefix: &str, d_model: usize, n_heads: usize) -> Result<Self, String> {
        Ok(TransformerBlock {
            ln1: LayerNorm::load(t, &format!("{prefix}.ln1"))?,
            qkv: Linear::load(t, &format!("{prefix}.qkv"))?,
            proj: Linear::load(t, &format!("{prefix}.proj"))?,
            ln2: LayerNorm::load(t, &format!("{prefix}.ln2"))?,
            ffn0: Linear::load(t, &format!("{prefix}.ffn.0"))?,
            ffn3: Linear::load(t, &format!("{prefix}.ffn.3"))?,
            n_heads,
            d_head: d_model / n_heads,
            d_model,
        })
    }

    pub fn forward_inplace(&self, x: &mut [f32], seq_len: usize) {
        let d = self.d_model;
        let nh = self.n_heads;
        let dh = self.d_head;
        let scale = 1.0 / (dh as f32).sqrt();

        let mut h = vec![0f32; d];
        let mut qkv_all = vec![0f32; seq_len * 3 * d];
        for t in 0..seq_len {
            self.ln1.apply(&x[t * d..(t + 1) * d], &mut h);
            self.qkv.apply(&h, &mut qkv_all[t * 3 * d..(t + 1) * 3 * d]);
        }

        let mut attn_out = vec![0f32; seq_len * d];
        let mut scores = vec![0f32; seq_len];
        for head in 0..nh {
            let h_off = head * dh;
            for tq in 0..seq_len {
                let q = &qkv_all[tq * 3 * d + h_off..tq * 3 * d + h_off + dh];
                for tk in 0..seq_len {
                    let k = &qkv_all[tk * 3 * d + d + h_off..tk * 3 * d + d + h_off + dh];
                    let mut dot = 0f32;
                    for i in 0..dh {
                        dot += q[i] * k[i];
                    }
                    scores[tk] = dot * scale;
                }
                softmax_inplace(&mut scores);
                let out_s = &mut attn_out[tq * d + h_off..tq * d + h_off + dh];
                for tk in 0..seq_len {
                    let w = scores[tk];
                    let v = &qkv_all[tk * 3 * d + 2 * d + h_off..tk * 3 * d + 2 * d + h_off + dh];
                    for i in 0..dh {
                        out_s[i] += w * v[i];
                    }
                }
            }
        }

        let mut tmp = vec![0f32; d];
        let mut ffn_h = vec![0f32; self.ffn0.n_out];
        for t in 0..seq_len {
            self.proj.apply(&attn_out[t * d..(t + 1) * d], &mut tmp);
            let row = &mut x[t * d..(t + 1) * d];
            for i in 0..d {
                row[i] += tmp[i];
            }
            self.ln2.apply(row, &mut h);
            self.ffn0.apply(&h, &mut ffn_h);
            for v in ffn_h.iter_mut() {
                *v = gelu(*v);
            }
            self.ffn3.apply(&ffn_h, &mut tmp);
            for i in 0..d {
                row[i] += tmp[i];
            }
        }
    }
}
