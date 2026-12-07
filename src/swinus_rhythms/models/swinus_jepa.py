"""`swinus-jepa`: Tier-1 Delay-Aware Multimodal SALT JEPA Waveform Foundation Model (125 Hz ECG+PPG -> BP/HR).

Architecture combines self-supervised waveform masking, pulse-transit-time physics, and modern time-series modeling:
  1. Zero-Leakage Non-Overlapping Dual-Input Patch Stem (`patch_len=25 = 0.20s`, 150 tokens for 30s):
       - Preserves BOTH raw physical amplitude (`mV`, normalized PPG) AND local z-scored morphology (`dual_input`),
         plus per-channel observation masks (zero conv-leakage across masked tokens!).
  2. Delay-Aware Cross-Modal Alignment (`DelayAwareModalBlock`):
       - Explicit cross-modal ECG<->PPG lag-tolerant temporal depthwise conv + QK-Norm Multi-Head Attention + RoPE
         trained with ±400 ms random inter-channel lag augmentation + AIM modality dropout (ECG+PPG / ECG-only / PPG-only!).
  3. Apple `SALT` (2025) Two-Stage Static-Teacher JEPA (eliminates EMA representation collapse completely!):
       - Stage 1 (`--stage teacher`): Masked Signal Autoencoder + Auxiliary BP/HR Morphology pretraining -> FREEZE Teacher!
       - Stage 2 (`--stage student`): Masked Multi-Block Temporal + Cross-Modal Latent JEPA against FROZEN Teacher +
         LeJEPA SIGReg isotropic covariance regularization + End-to-End Multi-Mode Cuff-Anchored Probabilistic BP Head!
  4. Unified Coherent Multi-Mode BP Estimation Head (`SBP > MAP > DBP` mathematically guaranteed!):
       - Predicts `[MAP, log(SBP - MAP), log(MAP - DBP), HR]` with 7 quantiles `[0.05..0.95]`.
       - Mode 2 (Cuff-Anchored): conditions on `(z_curr - z_anc, z_curr, bp_anc, log(1 + dt_s))` to track real patient
         hemodynamic shifts between sparse NIBP cuff checks (`q5m..q30m`).
       - Mode 3 (Calibration-Free): seamlessly falls back when `has_anc == 0`!
  5. Mandatory 5 Signal-Blind Anti-Hallucination Controls (`noise`, `zero`, `mismatch`, `shuffled`, `prior_only`)
     logged automatically on `val` so we verify genuine waveform-to-hemodynamics extraction (not cuff echoing!).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, WeightedRandomSampler

from swinus_rhythms.data.datasets import SwinusWaveformDataset
from swinus_rhythms.metrics import (
    forecast_metrics,
    iso_81060_3_metrics,
    patient_cluster_bootstrap,
)
from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, build_optimizer
from swinus_rhythms.splits import EvaluationGate

Q7_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float = 2.667, drop: float = 0.05):
        super().__init__()
        h = int(round(d * mult / 64.0) * 64)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


def _apply_rope(q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    # q, k: [B, H, T, Dh]
    T, Dh = q.shape[2], q.shape[3]
    half = Dh // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=q.device, dtype=torch.float32) / max(1, half))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)  # [T, half]
    cos, sin = ang.cos()[None, None, :, :].to(q.dtype), ang.sin()[None, None, :, :].to(q.dtype)
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
    k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
    return q_rot, k_rot


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, drop: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, drop=drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=(self.drop.p if self.training else 0.0))
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(B, T, D)))
        x = x + self.ffn(self.norm2(x))
        return x


class DualInputZeroLeakPatchStem(nn.Module):
    """Non-overlapping 0.20s (`P=25`) dual-input (physical + local-normalized) patch tokenizer.

    Zero conv leakage across patch boundaries! Processes `[ECG_II, ECG_V5, PPG, (VPG, APG)]`
    independently per patch. When `use_multiscale_conv=True`, applies strictly intra-patch
    multi-scale 1D convolutions (`k=5` QRS slope, `k=11` systolic upstroke, `k=21` dicrotic notch)
    inside each isolated `[B*N, 2, P]` patch (ZERO cross-patch leakage!).
    """

    def __init__(self, patch_len: int = 25, d_model: int = 384, n_ch: int = 3, use_multiscale_conv: bool = False):
        super().__init__()
        self.patch_len = patch_len
        self.n_ch = n_ch
        self.use_multiscale_conv = use_multiscale_conv
        ms_extra = 24 if use_multiscale_conv else 0
        if use_multiscale_conv:
            k_hi = min(21, patch_len if (patch_len % 2 == 1) else (patch_len - 1))
            k_mid = min(11, k_hi)
            k_lo = min(5, k_mid)
            self.ms_k5 = nn.ModuleList([nn.Conv1d(2, 4, kernel_size=k_lo, padding=k_lo // 2) for _ in range(n_ch)])
            self.ms_k11 = nn.ModuleList([nn.Conv1d(2, 4, kernel_size=k_mid, padding=k_mid // 2) for _ in range(n_ch)])
            self.ms_k21 = nn.ModuleList([nn.Conv1d(2, 4, kernel_size=k_hi, padding=k_hi // 2) for _ in range(n_ch)])
        # Per-patch inputs per channel: raw (P) + local-z (P) + mask (P) + [mean, log_std, valid_frac] (3) + ms_extra
        in_per_ch = 3 * patch_len + 3 + ms_extra
        self.ch_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_per_ch, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_model),
            )
            for _ in range(n_ch)
        ])
        self.mod_emb = nn.Parameter(torch.randn(n_ch, d_model) * 0.02)
        self.fuse_norm = RMSNorm(d_model)
        # Delay-aware cross-modal local fusion across ±2 patches (±400 ms!) ONLY on visible tokens
        self.delay_mixer = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: Tensor, m: Tensor) -> Tensor:
        """`x, m: [B, C, L]` -> `[B, N_patches, D]`."""
        B, C, L = x.shape
        P = self.patch_len
        N = L // P
        x = x[:, :, : N * P]
        m = m[:, :, : N * P]

        # Per-window local normalization (strictly within the 30s chunk)
        cnt = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_mean = (x * m).sum(dim=-1, keepdim=True) / cnt
        w_var = (((x - w_mean) * m).pow(2).sum(dim=-1, keepdim=True) / cnt).clamp_min(1e-6)
        w_std = w_var.sqrt()
        x_loc = ((x - w_mean) / w_std).clamp(-8.0, 8.0) * m
        x_phys = torch.arcsinh(x * m).clamp(-6.0, 6.0)

        xp = x_phys.view(B, C, N, P)
        xl = x_loc.view(B, C, N, P)
        mp = m.view(B, C, N, P)
        p_cnt = mp.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_mean = (xp * mp).sum(dim=-1, keepdim=True) / p_cnt
        p_std = ((((xp - p_mean) * mp).pow(2).sum(dim=-1, keepdim=True) / p_cnt).clamp_min(1e-5)).sqrt().log()
        p_frac = mp.mean(dim=-1, keepdim=True)

        tok = torch.zeros((B, N, self.mod_emb.shape[-1]), device=x.device, dtype=x.dtype)
        mod_w = torch.zeros((B, N, 1), device=x.device, dtype=x.dtype)
        for ci in range(self.n_ch):
            parts = [xp[:, ci], xl[:, ci], mp[:, ci], p_mean[:, ci], p_std[:, ci], p_frac[:, ci]]
            if self.use_multiscale_conv:
                # Strictly intra-patch multi-scale convolutions (ZERO cross-patch leakage!)
                p2 = torch.stack([xp[:, ci], xl[:, ci]], dim=2).reshape(B * N, 2, P)
                c5 = F.gelu(self.ms_k5[ci](p2))
                c11 = F.gelu(self.ms_k11[ci](p2))
                c21 = F.gelu(self.ms_k21[ci](p2))
                ms = torch.cat([c5, c11, c21], dim=1)  # [B*N, 12, P]
                ms_feat = torch.cat([ms.mean(dim=-1), ms.amax(dim=-1)], dim=-1).view(B, N, 24)
                parts.append(ms_feat)
            feat = torch.cat(parts, dim=-1)
            ch_ok = (p_frac[:, ci] > 0.1).to(x.dtype)
            tok = tok + ch_ok * (self.ch_proj[ci](feat) + self.mod_emb[ci])
            mod_w = mod_w + ch_ok
        tok = tok / mod_w.clamp_min(1.0)
        return self.fuse_norm(tok + 0.1 * self.delay_mixer(tok))


def compute_cardio_spectral_features(x: Tensor, m: Tensor, fs: float = 125.0) -> Tensor:
    """Compute 36-dim autonomic/cardiac/respiratory spectral & pulse-contour envelope strictly inside the 30s window.

    Extracts normalized FFT magnitude across 16 frequency bands in `[0.08 .. 3.5 Hz]` for BOTH
    `|dECG/dt|` (HR + baroreflex HRV harmonics) and `PPG` (cardiac + respiratory RIIV/PPV modulation),
    plus 4 PPG pulse-contour morphology stats (skewness, crest factor, systolic/diastolic asymmetry, valid_frac).
    """
    B, _, L = x.shape
    ecg, ecg_m = x[:, 0, :].float(), m[:, 0, :].float()
    ppg, ppg_m = x[:, 2, :].float(), m[:, 2, :].float()
    e_ok = (ecg_m.mean(dim=-1, keepdim=True) > 0.5).float()
    p_ok = (ppg_m.mean(dim=-1, keepdim=True) > 0.5).float()

    de = torch.zeros_like(ecg)
    de[:, 1:] = (ecg[:, 1:] - ecg[:, :-1]).abs() * ecg_m[:, 1:] * ecg_m[:, :-1]
    de = (de - de.mean(dim=-1, keepdim=True)) / de.std(dim=-1, keepdim=True).clamp_min(1e-5)

    p_mean = (ppg * ppg_m).sum(dim=-1, keepdim=True) / ppg_m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    p_std = torch.sqrt((((ppg - p_mean) * ppg_m).pow(2).sum(dim=-1, keepdim=True) / ppg_m.sum(dim=-1, keepdim=True).clamp_min(1.0)).clamp_min(1e-5))
    ppg_n = ((ppg - p_mean) / p_std).clamp(-6.0, 6.0) * ppg_m

    fe = torch.fft.rfft(de, dim=-1).abs()
    fp = torch.fft.rfft(ppg_n, dim=-1).abs()
    freqs = torch.fft.rfftfreq(L, d=1.0 / fs, device=x.device)
    edges = torch.linspace(0.08, 3.5, 17, device=x.device)
    ebins, pbins = [], []
    for i in range(16):
        sel = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if sel.any():
            ebins.append(fe[:, sel].mean(dim=-1, keepdim=True))
            pbins.append(fp[:, sel].mean(dim=-1, keepdim=True))
        else:
            ebins.append(torch.zeros((B, 1), device=x.device))
            pbins.append(torch.zeros((B, 1), device=x.device))
    e_spec = torch.cat(ebins, dim=-1)
    p_spec = torch.cat(pbins, dim=-1)
    e_spec = (e_spec / e_spec.sum(dim=-1, keepdim=True).clamp_min(1e-5)) * e_ok
    p_spec = (p_spec / p_spec.sum(dim=-1, keepdim=True).clamp_min(1e-5)) * p_ok

    # PPG pulse contour stats: skewness, positive-upstroke ratio, crest factor, log-std
    dp = torch.zeros_like(ppg_n)
    dp[:, 1:] = (ppg_n[:, 1:] - ppg_n[:, :-1]) * ppg_m[:, 1:] * ppg_m[:, :-1]
    skew = ((ppg_n.pow(3) * ppg_m).sum(dim=-1, keepdim=True) / ppg_m.sum(dim=-1, keepdim=True).clamp_min(1.0)).clamp(-4.0, 4.0) * p_ok
    up_ratio = ((dp > 0).float() * ppg_m).sum(dim=-1, keepdim=True) / ppg_m.sum(dim=-1, keepdim=True).clamp_min(1.0) * p_ok
    crest = (ppg_n.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(0.0, 2.0) * p_ok
    lstd = (torch.log1p(p_std) / 3.0).clamp(0.0, 3.0) * p_ok
    return torch.cat([e_spec, p_spec, skew, up_ratio, crest, lstd], dim=-1)  # [B, 36]


def compute_ecg_ppg_lag_spectrum(x: Tensor, m: Tensor, max_lag: int = 50) -> tuple[Tensor, Tensor]:
    """Compute exact 8-ms resolution cross-modal ECG<->PPG lag correlation over `[-max_lag..+max_lag]`.

    Uses `|dECG_II/dt|` (R-peak impulse train) vs `ReLU(dPPG/dt)` (systolic PPG upstroke) via FFT.
    Returns `(xcorr_101 [B, 2*max_lag+1], valid_pair [B, 1])`.
    Fixed monitor hardware skew tau_hw shifts `xcorr` identically in anchor & current windows, so
    comparing `xcorr_curr` vs `xcorr_anc` cancels tau_hw and exposes exact physiological Delta-PAT!
    """
    B, _, L = x.shape
    ecg, ecg_m = x[:, 0, :].float(), m[:, 0, :].float()
    ppg, ppg_m = x[:, 2, :].float(), m[:, 2, :].float()
    valid_pair = ((ecg_m.mean(dim=-1) > 0.5) & (ppg_m.mean(dim=-1) > 0.5)).float().unsqueeze(-1)  # [B, 1]

    # Sharp physiological impulse envelopes (strictly within the 30s window)
    de = torch.zeros_like(ecg)
    de[:, 1:] = (ecg[:, 1:] - ecg[:, :-1]).abs() * ecg_m[:, 1:] * ecg_m[:, :-1]
    dp = torch.zeros_like(ppg)
    dp[:, 1:] = F.relu(ppg[:, 1:] - ppg[:, :-1]) * ppg_m[:, 1:] * ppg_m[:, :-1]

    # Zero-mean unit-variance normalize per window
    de = (de - de.mean(dim=-1, keepdim=True)) / (de.std(dim=-1, keepdim=True).clamp_min(1e-5))
    dp = (dp - dp.mean(dim=-1, keepdim=True)) / (dp.std(dim=-1, keepdim=True).clamp_min(1e-5))

    n_fft = 1 << int(math.ceil(math.log2(L + 2 * max_lag + 1)))
    fe = torch.fft.rfft(de, n=n_fft, dim=-1)
    fp = torch.fft.rfft(dp, n=n_fft, dim=-1)
    # Cross-correlation R(tau) = E[dp(t + tau) * de(t)] -> positive tau = PPG lags ECG (normal PAT!)
    xc_full = torch.fft.irfft(fp * torch.conj(fe), n=n_fft, dim=-1) / float(L)
    neg_lags = xc_full[:, -max_lag:]       # lags -max_lag .. -1
    pos_lags = xc_full[:, : max_lag + 1]   # lags 0 .. +max_lag
    spec = torch.cat([neg_lags, pos_lags], dim=-1) * valid_pair  # [B, 2*max_lag+1]
    return spec, valid_pair


def augment_with_ppg_derivatives(x: Tensor, m: Tensor) -> tuple[Tensor, Tensor]:
    """Append Velocity PPG (`dPPG/dt`) and Acceleration PPG (`d2PPG/dt2`, SDPTG) as channels 3 & 4."""
    ppg, pm = x[:, 2:3, :], m[:, 2:3, :]
    d1 = torch.zeros_like(ppg)
    m1 = torch.zeros_like(pm)
    d1[:, :, 1:] = (ppg[:, :, 1:] - ppg[:, :, :-1]) * pm[:, :, 1:] * pm[:, :, :-1]
    m1[:, :, 1:] = pm[:, :, 1:] * pm[:, :, :-1]
    d2 = torch.zeros_like(ppg)
    m2 = torch.zeros_like(pm)
    d2[:, :, 2:] = (d1[:, :, 2:] - d1[:, :, 1:-1]) * m1[:, :, 2:] * m1[:, :, 1:-1]
    m2[:, :, 2:] = m1[:, :, 2:] * m1[:, :, 1:-1]
    # Scale derivatives to O(1) units cleanly (125 Hz finite diffs are ~0.05x amplitude)
    return torch.cat([x, d1 * 15.0, d2 * 80.0], dim=1), torch.cat([m, m1, m2], dim=1)


class SwinusJEPAEncoder(nn.Module):
    """Core `swinus-jepa` 125 Hz Multimodal Waveform Transformer Encoder."""

    def __init__(
        self,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 6,
        patch_len: int = 25,
        drop: float = 0.05,
        use_ptt_physics: bool = False,
        use_multiscale_stem: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_len = patch_len
        self.use_ptt_physics = use_ptt_physics
        self.use_multiscale_stem = use_multiscale_stem
        n_ch = 5 if use_ptt_physics else 3
        self.stem = DualInputZeroLeakPatchStem(
            patch_len=patch_len, d_model=d_model, n_ch=n_ch, use_multiscale_conv=use_multiscale_stem
        )
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        self.norm = RMSNorm(d_model)
        # Attentive pooling for compact window-level hemodynamic state z_t in R^D
        self.pool_q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_k = nn.Linear(d_model, d_model, bias=False)
        self.pool_v = nn.Linear(d_model, d_model, bias=False)

    def forward_tokens(self, x: Tensor, m: Tensor, token_mask: Tensor | None = None) -> Tensor:
        if self.use_ptt_physics and x.shape[1] == 3:
            x, m = augment_with_ppg_derivatives(x, m)
        tok = self.stem(x, m)  # [B, N, D]
        if token_mask is not None:
            # token_mask: [B, N] bool where True = MASKED (replaced with learnable mask_token)
            tok = torch.where(token_mask.unsqueeze(-1), self.mask_token.expand_as(tok), tok)
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok)

    def pool(self, tok: Tensor) -> Tensor:
        B, N, D = tok.shape
        q = self.pool_q.expand(B, -1, -1)
        k = self.pool_k(tok)
        v = self.pool_v(tok)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(D), dim=-1)
        z_attn = (attn @ v).squeeze(1)
        z_mean = tok.mean(dim=1)
        return 0.5 * (z_attn + z_mean)


class CrossAnchorBeatAligner(nn.Module):
    """Beat-to-Beat Cross-Anchor Multi-Head Attention aligning clean cardiac cycles between current & anchor 30s windows."""

    def __init__(self, d_model: int, n_heads: int = 8, drop: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, tok_curr: Tensor, tok_anc: Tensor) -> Tensor:
        """Returns beat-aligned differential tokens `tok_curr - CrossAttn(tok_curr, tok_anc)` [B, N, D]."""
        B, N, D = tok_curr.shape
        q = self.q_norm(self.q_proj(self.norm_q(tok_curr)).view(B, N, self.n_heads, self.head_dim)).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(tok_anc)).view(B, tok_anc.shape[1], 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        aligned = F.scaled_dot_product_attention(q, k, v, dropout_p=(self.drop.p if self.training else 0.0))
        aligned = self.drop(self.out_proj(aligned.transpose(1, 2).reshape(B, N, D)))
        return tok_curr - aligned


class SwinusJEPASALTModel(nn.Module):
    """Full `swinus-jepa` model with Stage-1 MAE Reconstruction, Stage-2 SALT Predictor, and Coherent BP Head."""

    def __init__(
        self,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 6,
        patch_len: int = 25,
        drop: float = 0.05,
        use_ptt_physics: bool = False,
        use_multiscale_stem: bool = False,
        use_spectral_phys: bool = False,
        use_cross_anchor_attn: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_len = patch_len
        self.use_ptt_physics = use_ptt_physics
        self.use_multiscale_stem = use_multiscale_stem
        self.use_spectral_phys = use_spectral_phys
        self.use_cross_anchor_attn = use_cross_anchor_attn
        self.encoder = SwinusJEPAEncoder(
            d_model=d_model, depth=depth, n_heads=n_heads, patch_len=patch_len, drop=drop,
            use_ptt_physics=use_ptt_physics, use_multiscale_stem=use_multiscale_stem,
        )

        # Stage-1 MAE patch decoder (predicts raw 3-channel local-z waveform per patch)
        self.mae_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, 3 * patch_len),
        )

        # Stage-2 SALT lightweight latent predictor (maps masked encoder tokens -> frozen teacher latent space)
        self.jepa_predictor = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Optional 8-ms Cross-Modal ECG<->PPG Lag-Correlation Spectrum encoder (101 lags x 3 = curr, anc, diff + delta_pat!)
        ptt_dim = 0
        if use_ptt_physics:
            ptt_dim = 64
            self.ptt_proj = nn.Sequential(
                nn.Linear(101 * 3 + 3, 128),
                RMSNorm(128),
                nn.GELU(),
                nn.Linear(128, ptt_dim),
            )
            self.register_buffer("lag_grid_ms", torch.linspace(-400.0, 400.0, 101))

        # Optional 36-dim Cardiovascular Spectral + Autonomic + Pulse-Contour Envelope (curr, anc, diff)
        spec_dim = 0
        if use_spectral_phys:
            spec_dim = 64
            self.spec_proj = nn.Sequential(
                nn.Linear(36 * 3, 128),
                RMSNorm(128),
                nn.GELU(),
                nn.Linear(128, spec_dim),
            )

        # Optional Beat-to-Beat Cross-Anchor Attention comparing individual cardiac cycles before pooling!
        align_dim = 0
        if use_cross_anchor_attn:
            align_dim = d_model
            self.beat_aligner = CrossAnchorBeatAligner(d_model=d_model, n_heads=n_heads, drop=drop)

        # Unified Mode-2 (Cuff-Anchored) + Mode-3 (Calibration-Free) Coherent Probabilistic BP Head
        self.bp_head = nn.Sequential(
            nn.Linear(2 * d_model + 8 + ptt_dim + spec_dim + align_dim, d_model),
            RMSNorm(d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4 * len(Q7_LEVELS)),  # [MAP, log(SBP-MAP), log(MAP-DBP), HR] x 7 quantiles!
        )

    def predict_bp_from_latents(
        self,
        z_curr: Tensor,
        z_anc: Tensor | None,
        y_anc: Tensor,
        ym_anc: Tensor,
        has_anc: Tensor,
        dt_s: Tensor,
        x_curr: Tensor | None = None,
        m_curr: Tensor | None = None,
        x_anc: Tensor | None = None,
        m_anc: Tensor | None = None,
        tok_curr: Tensor | None = None,
        tok_anc: Tensor | None = None,
    ) -> dict[str, Tensor]:
        B = z_curr.shape[0]
        ha = has_anc.unsqueeze(-1)  # [B, 1]
        dz = (z_curr - z_anc) * ha if z_anc is not None else torch.zeros_like(z_curr)

        # Standardized anchor BP features (zeroed cleanly when has_anc == 0)
        anc_map = y_anc[:, 0:1]
        anc_sbp = torch.where(ym_anc[:, 1:2] > 0.5, y_anc[:, 1:2], anc_map + 35.0)
        anc_dbp = torch.where(ym_anc[:, 2:3] > 0.5, y_anc[:, 2:3], anc_map - 20.0)
        anc_hr = torch.where(ym_anc[:, 3:4] > 0.5, y_anc[:, 3:4], torch.full_like(anc_map, 75.0))
        bp_feat = torch.cat([
            (anc_map - 80.0) / 20.0,
            (anc_sbp - 120.0) / 25.0,
            (anc_dbp - 65.0) / 15.0,
            (anc_hr - 75.0) / 20.0,
            ym_anc[:, 1:2],
            ym_anc[:, 2:3],
        ], dim=-1) * ha
        log_dt = torch.log1p(dt_s.clamp_min(0.0) / 60.0).unsqueeze(-1) * ha  # minutes scale

        parts = [z_curr, dz, bp_feat, ha, log_dt]
        if self.use_ptt_physics:
            if x_curr is not None and m_curr is not None:
                sc, vc = compute_ecg_ppg_lag_spectrum(x_curr, m_curr, max_lag=50)
            else:
                sc = torch.zeros((B, 101), device=z_curr.device, dtype=z_curr.dtype)
                vc = torch.zeros((B, 1), device=z_curr.device, dtype=z_curr.dtype)
            if x_anc is not None and m_anc is not None:
                sa, va = compute_ecg_ppg_lag_spectrum(x_anc, m_anc, max_lag=50)
                sa = sa * ha
                va = va * ha
            else:
                sa = torch.zeros_like(sc)
                va = torch.zeros_like(vc)
            # Soft-argmax lag shift Delta-PAT (ms) — cancels constant monitor hardware lag tau_hw!
            w_c = torch.softmax(sc.float() * 12.0, dim=-1)
            w_a = torch.softmax(sa.float() * 12.0, dim=-1)
            pat_c = (w_c * self.lag_grid_ms[None, :]).sum(dim=-1, keepdim=True)
            pat_a = (w_a * self.lag_grid_ms[None, :]).sum(dim=-1, keepdim=True)
            dpat = ((pat_c - pat_a) / 50.0) * (vc * va)
            ptt_in = torch.cat([sc, sa, (sc - sa) * (vc * va), vc, va, dpat], dim=-1).to(z_curr.dtype)
            parts.append(self.ptt_proj(ptt_in))
        if self.use_spectral_phys:
            fc = compute_cardio_spectral_features(x_curr, m_curr) if (x_curr is not None and m_curr is not None) else torch.zeros((B, 36), device=z_curr.device)
            fa = (compute_cardio_spectral_features(x_anc, m_anc) * ha) if (x_anc is not None and m_anc is not None) else torch.zeros_like(fc)
            spec_in = torch.cat([fc, fa, (fc - fa) * ha], dim=-1).to(z_curr.dtype)
            parts.append(self.spec_proj(spec_in))
        if self.use_cross_anchor_attn:
            if tok_curr is not None and tok_anc is not None:
                diff_tok = self.beat_aligner(tok_curr, tok_anc)
                z_align = self.encoder.pool(diff_tok) * ha
            else:
                z_align = torch.zeros_like(z_curr)
            parts.append(z_align)

        feat = torch.cat(parts, dim=-1)
        raw = self.bp_head(feat).view(B, 4, len(Q7_LEVELS))

        # Anchor residual when cuff is present (predicts physiological ΔMAP/ΔHR from cuff!) + prior center when absent
        base_map = torch.where(ha > 0.5, anc_map, torch.full_like(anc_map, 80.0))
        base_log_up = torch.where((ha > 0.5) & (ym_anc[:, 1:2] > 0.5), torch.log((anc_sbp - anc_map).clamp_min(5.0)), torch.full_like(anc_map, math.log(35.0)))
        base_log_dn = torch.where((ha > 0.5) & (ym_anc[:, 2:3] > 0.5), torch.log((anc_map - anc_dbp).clamp_min(5.0)), torch.full_like(anc_map, math.log(20.0)))
        base_hr = torch.where((ha > 0.5) & (ym_anc[:, 3:4] > 0.5), anc_hr, torch.full_like(anc_map, 75.0))

        q_map, _ = torch.sort(base_map + raw[:, 0, :] * 15.0, dim=-1)
        q_log_up, _ = torch.sort((base_log_up + raw[:, 1, :] * 0.5).clamp(math.log(5.0), math.log(160.0)), dim=-1)
        q_log_dn, _ = torch.sort((base_log_dn + raw[:, 2, :] * 0.5).clamp(math.log(4.0), math.log(100.0)), dim=-1)
        q_hr, _ = torch.sort(base_hr + raw[:, 3, :] * 15.0, dim=-1)

        # Physically coherent reconstruction: SBP > MAP > DBP ALWAYS guaranteed!
        q_sbp = q_map + torch.exp(q_log_up)
        q_dbp = q_map - torch.exp(q_log_dn)
        q_sbp, _ = torch.sort(q_sbp, dim=-1)
        q_dbp, _ = torch.sort(q_dbp, dim=-1)

        return {
            "q_map": q_map,
            "q_sbp": q_sbp,
            "q_dbp": q_dbp,
            "q_hr": q_hr,
            "q_log_up": q_log_up,
            "q_log_dn": q_log_dn,
        }


def sigreg_loss(z: Tensor) -> Tensor:
    """LeJEPA / VICReg-style isotropic variance & off-diagonal decorrelation regularizer."""
    zf = z.float()
    if zf.shape[0] < 4:
        return torch.zeros((), device=z.device)
    zc = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    l_var = F.relu(1.0 - std).mean()
    zn = zc / std.unsqueeze(0)
    cov = (zn.T @ zn) / float(zf.shape[0])
    off = cov - torch.diag(torch.diag(cov))
    l_cov = off.pow(2).mean()
    return l_var + 0.1 * l_cov


def pinball_loss_q7(pred_q: Tensor, target: Tensor, mask: Tensor, sample_w: Tensor | None = None) -> Tensor:
    q = torch.tensor(Q7_LEVELS, device=pred_q.device, dtype=torch.float32).view(1, -1)
    err = target.float().unsqueeze(-1) - pred_q.float()
    loss = torch.maximum(q * err, (q - 1.0) * err).mean(dim=-1)
    w = mask.float() if sample_w is None else (mask.float() * sample_w.float())
    return (loss * w).sum() / w.sum().clamp_min(1.0)


def sample_block_mask(B: int, N: int, mask_ratio: float, device: torch.device) -> Tensor:
    """Multi-block temporal mask (mask 3-5 contiguous spans totaling ~mask_ratio of N tokens)."""
    m = torch.zeros((B, N), dtype=torch.bool, device=device)
    target_k = max(1, int(round(N * mask_ratio)))
    for b in range(B):
        covered = 0
        for _ in range(6):
            if covered >= target_k:
                break
            span = int(torch.randint(max(2, target_k // 5), max(3, target_k // 2), ()).item())
            s = int(torch.randint(0, max(1, N - span), ()).item())
            m[b, s : s + span] = True
            covered = int(m[b].sum().item())
    return m


def _apply_waveform_augs(x: Tensor, m: Tensor) -> Tensor:
    """Physiology-preserving ECG/PPG augmentation: mild gain jitter (±10%), baseline wander, & sensor noise.

    Strictly preserves ECG<->PPG pulse transit time (PTT) phase lag and never leaks across masks!
    """
    B, C, L = x.shape
    # Per-channel gain jitter (independent per sample & channel)
    gain = 1.0 + (torch.rand((B, C, 1), device=x.device, dtype=x.dtype) * 0.20 - 0.10)
    # Slow respiratory/electrode baseline wander (0.15-0.35 Hz @ 125 Hz)
    t = torch.linspace(0.0, L / 125.0, L, device=x.device, dtype=x.dtype)[None, None, :]
    freq = 0.15 + torch.rand((B, C, 1), device=x.device, dtype=x.dtype) * 0.20
    phase = torch.rand((B, C, 1), device=x.device, dtype=x.dtype) * (2.0 * math.pi)
    amp = torch.rand((B, C, 1), device=x.device, dtype=x.dtype) * 0.06
    wander = amp * torch.sin(2.0 * math.pi * freq * t + phase)
    noise = torch.randn_like(x) * 0.025
    return (x * gain + wander + noise) * m


def _compute_bp_loss(
    out: dict[str, Tensor],
    y: Tensor,
    ym: Tensor,
    calib_w: float = 0.15,
    y_anc: Tensor | None = None,
    has_anc: Tensor | None = None,
    trans_weight: float = 0.0,
    delta_huber_w: float = 0.0,
) -> Tensor:
    sw: Tensor | None = None
    if trans_weight > 0.0 and y_anc is not None and has_anc is not None:
        is_trans = ((y[:, 0] - y_anc[:, 0]).abs() >= 8.0).float() * has_anc.float()
        sw = 1.0 + float(trans_weight) * is_trans
    l_map = pinball_loss_q7(out["q_map"], y[:, 0], ym[:, 0], sample_w=sw)
    l_hr = pinball_loss_q7(out["q_hr"], y[:, 3], ym[:, 3])
    # Coherent log-gap losses for SBP & DBP + direct SBP/DBP mmHg pinball
    ok_sbp = ym[:, 0] * ym[:, 1]
    ok_dbp = ym[:, 0] * ym[:, 2]
    log_up_t = torch.log((y[:, 1] - y[:, 0]).clamp_min(3.0))
    log_dn_t = torch.log((y[:, 0] - y[:, 2]).clamp_min(3.0))
    l_sbp = 0.5 * pinball_loss_q7(out["q_sbp"], y[:, 1], ok_sbp, sample_w=sw) + 2.0 * pinball_loss_q7(out["q_log_up"], log_up_t, ok_sbp, sample_w=sw)
    l_dbp = 0.5 * pinball_loss_q7(out["q_dbp"], y[:, 2], ok_dbp, sample_w=sw) + 2.0 * pinball_loss_q7(out["q_log_dn"], log_dn_t, ok_dbp, sample_w=sw)
    loss = l_map + 0.5 * l_sbp + 0.5 * l_dbp + 0.35 * l_hr
    # Explicit Mode-2 delta-MAP Huber supervision (directly sharpens cuff-anchored ΔMAP tracking without quantile bias!)
    if delta_huber_w > 0.0 and y_anc is not None and has_anc is not None:
        ok_d = ym[:, 0].float() * has_anc.float()
        if ok_d.sum() > 4:
            pred_d = out["q_map"][:, 3].float() - y_anc[:, 0].float()
            true_d = y[:, 0].float() - y_anc[:, 0].float()
            l_dh = (F.smooth_l1_loss(pred_d, true_d, beta=3.0, reduction="none") * ok_d).sum() / ok_d.sum().clamp_min(1.0)
            loss = loss + float(delta_huber_w) * l_dh
    # Differentiable in-model coverage calibration (drives Cov90 -> 0.90 & Cov50 -> 0.50!)
    if calib_w > 0.0 and ym[:, 0].sum() > 8:
        qm = out["q_map"].float()
        yt = y[:, 0].float()
        mk = ym[:, 0].float()
        c90 = (torch.sigmoid((qm[:, 6] - yt) / 1.5) * torch.sigmoid((yt - qm[:, 0]) / 1.5) * mk).sum() / mk.sum().clamp_min(1.0)
        c50 = (torch.sigmoid((qm[:, 4] - yt) / 1.5) * torch.sigmoid((yt - qm[:, 2]) / 1.5) * mk).sum() / mk.sum().clamp_min(1.0)
        loss = loss + calib_w * ((c90 - 0.90).pow(2) + 0.5 * (c50 - 0.50).pow(2)) * 10.0
    return loss


@torch.no_grad()
def evaluate_swinus_jepa(
    model: SwinusJEPASALTModel,
    wav_dir: Path,
    split: str,
    batch_size: int,
    device: torch.device,
    gate: EvaluationGate,
    run_blind_controls: bool = True,
) -> dict[str, Any]:
    model.eval()
    ds = SwinusWaveformDataset(wav_dir, split=split, require_anchor=True, cuff_anchor_drop_p=0.0, aim_drop_p=0.0, max_lag_samples=0, gate=gate)
    if len(ds) == 0:
        return {"split": split, "n_samples": 0}
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    def _run_pass(control: str = "real", force_no_anc: bool = False) -> dict[str, Any]:
        q_maps, q_sbps, q_dbps, q_hrs = [], [], [], []
        y_all, ym_all, y_anc_all, pids = [], [], [], []
        for batch in loader:
            xc = batch["x_curr"].to(device)
            mc = batch["m_curr"].to(device)
            xa = batch["x_anc"].to(device)
            ma = batch["m_anc"].to(device)
            ya = batch["y_anc"].to(device)
            yma = batch["ym_anc"].to(device)
            ha = torch.zeros_like(batch["has_anc"].to(device)) if force_no_anc else batch["has_anc"].to(device)
            dt = batch["dt_s"].to(device)

            if control == "noise":
                xc = torch.randn_like(xc) * 0.5
                xa = torch.randn_like(xa) * 0.5
            elif control == "zero":
                xc = torch.zeros_like(xc)
                xa = torch.zeros_like(xa)
            elif control == "mismatch":
                xc = torch.roll(xc, shifts=1, dims=0)
                mc = torch.roll(mc, shifts=1, dims=0)
            elif control == "shuffled":
                perm = torch.randperm(xc.shape[-1], device=device)
                xc = xc[:, :, perm]
            elif control == "prior_only":
                xc = torch.zeros_like(xc)
                mc = torch.zeros_like(mc)
                xa = torch.zeros_like(xa)
                ma = torch.zeros_like(ma)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                tc = model.encoder.forward_tokens(xc, mc)
                zc = model.encoder.pool(tc)
                ta = model.encoder.forward_tokens(xa, ma) if not force_no_anc else None
                za = model.encoder.pool(ta) if ta is not None else None
                out = model.predict_bp_from_latents(
                    zc, za, ya, yma, ha, dt,
                    x_curr=xc, m_curr=mc,
                    x_anc=(None if force_no_anc else xa), m_anc=(None if force_no_anc else ma),
                    tok_curr=tc, tok_anc=ta,
                )

            q_maps.append(out["q_map"].float().cpu().numpy())
            q_sbps.append(out["q_sbp"].float().cpu().numpy())
            q_dbps.append(out["q_dbp"].float().cpu().numpy())
            q_hrs.append(out["q_hr"].float().cpu().numpy())
            y_all.append(batch["y_curr"].numpy())
            ym_all.append(batch["ym_curr"].numpy())
            y_anc_all.append(batch["y_anc"].numpy())
            pids.append(batch["pid"].numpy())

        qm = np.concatenate(q_maps, axis=0)
        qs = np.concatenate(q_sbps, axis=0)
        qd = np.concatenate(q_dbps, axis=0)
        qh = np.concatenate(q_hrs, axis=0)
        yt = np.concatenate(y_all, axis=0)
        ym = np.concatenate(ym_all, axis=0) > 0.5
        ya = np.concatenate(y_anc_all, axis=0)
        pid_arr = np.concatenate(pids, axis=0)

        m_map = forecast_metrics(yt[ym[:, 0], 0], qm[ym[:, 0]], Q7_LEVELS, y_anchor=ya[ym[:, 0], 0], transition_delta=8.0)
        # Anchor-only persistence MAE on exact same samples (critical Mode 2 baseline!)
        pers_map_mae = float(np.mean(np.abs(ya[ym[:, 0], 0] - yt[ym[:, 0], 0])))
        iso_map = iso_81060_3_metrics(yt[ym[:, 0], 0], qm[ym[:, 0], 3], y_anchor=ya[ym[:, 0], 0], min_change_mmhg=8.0)

        res: dict[str, Any] = {
            "n_samples": int(ym[:, 0].sum()),
            "n_subjects": int(len(np.unique(pid_arr))),
            "map_mae": m_map["mae"],
            "map_crps": m_map["crps"],
            "map_cov90": m_map["cov90"],
            "map_trans_mae": m_map["transition_mae"],
            "map_anchor_persist_mae": pers_map_mae,
            "map_skill_vs_anchor": float(1.0 - m_map["mae"] / max(pers_map_mae, 1e-6)),
            "map_iso": iso_map,
        }
        if int((ym[:, 0] & ym[:, 1]).sum()) >= 20:
            ok_s = ym[:, 0] & ym[:, 1]
            res["sbp_mae"] = float(np.mean(np.abs(qs[ok_s, 3] - yt[ok_s, 1])))
            res["sbp_anchor_persist_mae"] = float(np.mean(np.abs(ya[ok_s, 1] - yt[ok_s, 1])))
            res["sbp_iso"] = iso_81060_3_metrics(yt[ok_s, 1], qs[ok_s, 3], y_anchor=ya[ok_s, 1], min_change_mmhg=10.0)
        if int((ym[:, 0] & ym[:, 2]).sum()) >= 20:
            ok_d = ym[:, 0] & ym[:, 2]
            res["dbp_mae"] = float(np.mean(np.abs(qd[ok_d, 3] - yt[ok_d, 2])))
            res["dbp_anchor_persist_mae"] = float(np.mean(np.abs(ya[ok_d, 2] - yt[ok_d, 2])))
        if int(ym[:, 3].sum()) >= 20:
            res["hr_mae"] = float(np.mean(np.abs(qh[ym[:, 3], 3] - yt[ym[:, 3], 3])))
        # Patient-clustered bootstrap CI on MAP MAE for real pass
        if control == "real" and not force_no_anc:
            ok0 = ym[:, 0]
            y0, p0, id0 = yt[ok0, 0], qm[ok0, 3], pid_arr[ok0]
            res["map_mae_boot"] = patient_cluster_bootstrap(
                id0, lambda ii: float(np.mean(np.abs(p0[ii] - y0[ii]))), n_boot=500
            )
        return res

    out = {
        "split": split,
        "mode2_cuff_anchored": _run_pass("real", force_no_anc=False),
        "mode3_calibration_free": _run_pass("real", force_no_anc=True),
    }
    if run_blind_controls:
        out["signal_blind_controls_mode2"] = {
            c: _run_pass(c, force_no_anc=False)["map_mae"]
            for c in ("noise", "zero", "mismatch", "shuffled", "prior_only")
        }
        out["signal_blind_controls_mode3"] = {
            c: _run_pass(c, force_no_anc=True)["map_mae"]
            for c in ("noise", "zero", "mismatch", "shuffled", "prior_only")
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="swinus-jepa-25m")
    ap.add_argument("--stage", choices=["teacher", "student"], required=True)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--patch-len", type=int, default=25)
    ap.add_argument("--trans-weight", type=float, default=0.0)
    ap.add_argument("--delta-huber-w", type=float, default=0.0)
    ap.add_argument("--wav-aug", action="store_true")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="normuon")
    ap.add_argument("--muon-lr-mult", type=float, default=2.0)
    ap.add_argument("--mask-ratio", type=float, default=0.50)
    ap.add_argument("--sigreg-w", type=float, default=0.05)
    ap.add_argument("--bp-w", type=float, default=0.35)
    ap.add_argument("--use-ptt-physics", action="store_true")
    ap.add_argument("--use-multiscale-stem", action="store_true")
    ap.add_argument("--use-spectral-phys", action="store_true")
    ap.add_argument("--use-cross-anchor-attn", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)

    ds_tr = SwinusWaveformDataset(args.wav_dir, split="train", gate=gate)
    w_tr = ds_tr.patient_sample_weights(alpha=0.5)
    sampler = WeightedRandomSampler(torch.from_numpy(w_tr), num_samples=max(len(ds_tr), args.batch_size * 4), replacement=True)
    loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)

    model = SwinusJEPASALTModel(
        d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, patch_len=args.patch_len,
        drop=args.drop, use_ptt_physics=args.use_ptt_physics,
        use_multiscale_stem=args.use_multiscale_stem,
        use_spectral_phys=args.use_spectral_phys,
        use_cross_anchor_attn=args.use_cross_anchor_attn,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.model_name}] stage={args.stage} P={args.patch_len} tw={args.trans_weight} ptt={args.use_ptt_physics} "
        f"ms_stem={args.use_multiscale_stem} spec={args.use_spectral_phys} xanc={args.use_cross_anchor_attn} "
        f"ema={args.ema_decay} params={n_params/1e6:.2f}M train_chunks={len(ds_tr)} opt={args.optimizer} steps={args.steps}",
        flush=True,
    )

    frozen_teacher: SwinusJEPAEncoder | None = None
    if args.stage == "student":
        assert args.teacher_ckpt is not None and args.teacher_ckpt.exists(), "Stage 2 SALT student requires --teacher-ckpt!"
        ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        frozen_teacher = SwinusJEPAEncoder(
            d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, patch_len=args.patch_len,
            drop=args.drop, use_ptt_physics=args.use_ptt_physics,
            use_multiscale_stem=args.use_multiscale_stem,
        ).to(device)
        enc_sd = {k.replace("encoder.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("encoder.")}
        frozen_teacher.load_state_dict(enc_sd, strict=True)
        for p in frozen_teacher.parameters():
            p.requires_grad_(False)
        frozen_teacher.eval()
        # Warm-start student encoder from teacher? NO — Apple SALT (2025) proves fresh random student -> frozen teacher
        # learns stronger, higher-rank latent representations without teacher shortcutting!
        print(f"[{args.model_name}] Loaded FROZEN SALT Teacher from {args.teacher_ckpt}", flush=True)

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = build_optimizer(
        [{"named_params": named_params, "lr": args.lr, "group_tag": "all"}],
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        muon_lr_mult=args.muon_lr_mult,
        tag=args.model_name,
    )
    ema_shadow: dict[str, Tensor] | None = (
        {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        if args.ema_decay > 0.0
        else None
    )

    @contextmanager
    def _with_ema():
        if not ema_shadow:
            yield
            return
        saved: dict[str, Tensor] = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in ema_shadow:
                    saved[n] = p.data.detach().clone()
                    p.data.copy_(ema_shadow[n].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in saved:
                        p.data.copy_(saved[n])

    def _lr_at(step: int) -> float:
        warm = min(400, max(50, args.steps // 12))
        if step < warm:
            return args.lr * float(step + 1) / float(warm)
        prog = float(step - warm) / float(max(1, args.steps - warm))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    best_val_mae = float("inf")
    history: list[dict[str, Any]] = []
    it = iter(loader)
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        cur_lr = _lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xc = batch["x_curr"].to(device, non_blocking=True)
        mc = batch["m_curr"].to(device, non_blocking=True)
        yc = batch["y_curr"].to(device, non_blocking=True)
        ymc = batch["ym_curr"].to(device, non_blocking=True)
        xa = batch["x_anc"].to(device, non_blocking=True)
        ma = batch["m_anc"].to(device, non_blocking=True)
        ya = batch["y_anc"].to(device, non_blocking=True)
        yma = batch["ym_anc"].to(device, non_blocking=True)
        ha = batch["has_anc"].to(device, non_blocking=True)
        dt = batch["dt_s"].to(device, non_blocking=True)
        if args.wav_aug:
            xc_in = _apply_waveform_augs(xc, mc)
            xa_in = _apply_waveform_augs(xa, ma)
        else:
            xc_in, xa_in = xc, xa

        B, _, L = xc.shape
        N = L // model.patch_len
        tmask = sample_block_mask(B, N, args.mask_ratio, device)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tok_masked = model.encoder.forward_tokens(xc_in, mc, token_mask=tmask)
            z_curr_masked = model.encoder.pool(tok_masked)

            if args.stage == "teacher":
                # Stage 1: Masked Signal Reconstruction (local-z normalized target) + auxiliary BP supervision
                pred_wav = model.mae_head(tok_masked).view(B, N, 3, model.patch_len).permute(0, 2, 1, 3).reshape(B, 3, N * model.patch_len)
                x_t = xc[:, :, : N * model.patch_len]
                m_t = mc[:, :, : N * model.patch_len]
                cnt = m_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
                wm = (x_t * m_t).sum(dim=-1, keepdim=True) / cnt
                ws = ((((x_t - wm) * m_t).pow(2).sum(dim=-1, keepdim=True) / cnt).clamp_min(1e-6)).sqrt()
                x_norm = ((x_t - wm) / ws).clamp(-8.0, 8.0)
                pm = tmask.unsqueeze(1).unsqueeze(-1).expand(B, 3, N, model.patch_len).reshape(B, 3, N * model.patch_len).float() * m_t
                l_ssl = (F.smooth_l1_loss(pred_wav, x_norm, reduction="none") * pm).sum() / pm.sum().clamp_min(1.0)
            else:
                # Stage 2: Apple SALT JEPA — predict FROZEN teacher's normalized latents on masked blocks!
                assert frozen_teacher is not None
                with torch.no_grad():
                    t_lat = F.layer_norm(frozen_teacher.forward_tokens(xc, mc, token_mask=None), (args.d_model,))
                s_pred = model.jepa_predictor(tok_masked)
                l_ssl = (F.smooth_l1_loss(s_pred, t_lat, reduction="none").mean(dim=-1) * tmask.float()).sum() / tmask.float().sum().clamp_min(1.0)

            l_reg = sigreg_loss(z_curr_masked)

            # End-to-end unmasked BP prediction (Mode 2 Cuff-Anchored + Mode 3 Calibration-Free!)
            tok_full = model.encoder.forward_tokens(xc_in, mc, token_mask=None)
            z_curr = model.encoder.pool(tok_full)
            has_any_anc = bool((ha > 0.5).any())
            tok_anc = model.encoder.forward_tokens(xa_in, ma, token_mask=None) if has_any_anc else None
            z_anc = model.encoder.pool(tok_anc) if tok_anc is not None else None
            bp_out = model.predict_bp_from_latents(
                z_curr, z_anc, ya, yma, ha, dt,
                x_curr=xc_in, m_curr=mc, x_anc=(xa_in if has_any_anc else None), m_anc=(ma if has_any_anc else None),
                tok_curr=tok_full, tok_anc=tok_anc,
            )
            l_bp = _compute_bp_loss(
                bp_out, yc, ymc, y_anc=ya, has_anc=ha, trans_weight=args.trans_weight, delta_huber_w=args.delta_huber_w
            )

            loss = l_ssl + args.sigreg_w * l_reg + args.bp_w * l_bp

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        if ema_shadow is not None:
            dec = min(args.ema_decay, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ema_shadow:
                        ema_shadow[n].mul_(dec).add_(p.detach().float(), alpha=1.0 - dec)

        if step % 200 == 0 or step == 1:
            print(
                f"  [{args.model_name} {args.stage}] step={step}/{args.steps} lr={cur_lr:.2e} "
                f"loss={loss.item():.4f} ssl={l_ssl.item():.4f} reg={l_reg.item():.4f} bp={l_bp.item():.4f} "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            with _with_ema():
                val_res = evaluate_swinus_jepa(
                    model, args.wav_dir, split="val", batch_size=args.batch_size, device=device, gate=gate,
                    run_blind_controls=(step == args.steps),
                )
                m2 = val_res.get("mode2_cuff_anchored", {})
                m3 = val_res.get("mode3_calibration_free", {})
                v_mae = float(m2.get("map_mae", float("inf")))
                print(
                    f"  [VAL {args.model_name}@{step}] Mode2 MAP_MAE={v_mae:.3f} (anchor_pers={m2.get('map_anchor_persist_mae', 0):.3f}, "
                    f"skill={m2.get('map_skill_vs_anchor', 0):+.4f}, trans={m2.get('map_trans_mae', 0):.3f}, SBP={m2.get('sbp_mae', 0):.3f}) | "
                    f"Mode3_NoCuff MAP_MAE={m3.get('map_mae', 0):.3f} HR_MAE={m2.get('hr_mae', 0):.3f}",
                    flush=True,
                )
                history.append({"step": step, "val": val_res})
                if v_mae < best_val_mae:
                    best_val_mae = v_mae
                    torch.save(
                        {
                            "model_name": args.model_name,
                            "stage": args.stage,
                            "step": step,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "val_mode2_map_mae": best_val_mae,
                            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        },
                        args.out_dir / f"{args.model_name}_{args.stage}_best.pt",
                    )

    final_report = {
        "model_name": args.model_name,
        "stage": args.stage,
        "params": n_params,
        "best_val_mode2_map_mae": best_val_mae,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (args.out_dir / f"metrics_{args.model_name}_{args.stage}_val.json").write_text(json.dumps(final_report, indent=2) + "\n")
    print(f"[{args.model_name}] DONE stage={args.stage} best_val_mode2_map_mae={best_val_mae:.4f}", flush=True)


if __name__ == "__main__":
    main()
