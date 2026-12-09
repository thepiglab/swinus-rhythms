"""`Swinus Rhythms HAM-v2` (`swinus-ham-v2-{209m,1.5b,60m-deltanet,14m-edge}`):
Zero-Lag, Exact Event-Timing, 44-Channel Causal Intervention & Physiological Precursor Forecaster.

Single-model architecture (ZERO ensembles, STRICTLY Western weights, `HF_HUB_OFFLINE=1`) built on
`unified_v4_causal` (44 channels = 16 hemodynamic + 8 causal ECG + 20 causal anesthesia/vasopressor/
ventilator/BIS/CO/SVV/perfusion-index/ICP drivers) to directly solve right-shifted mean-reversion lag:

  1. Strictly Causal 5-Tick Trimmed-Mean Arterial Flush Despiker (`_causal_despike_abp`) —
     pure min/max/add ops (ONNX opset-17 & Rust-WASM native), prevents catheter flushes from
     hijacking `last_map` or local scale.
  2. On-The-Fly 16-Channel Causal Precursor Bank (`44 -> 60` channels) — multi-scale MAP/HR
     velocities & acceleration (`3/12/36` steps), Pulse Pressure, Shock Index, Modified Shock Index,
     Baroreflex Divergence (`z(dHR) - z(dMAP)`), and Pharmacodynamic/Ventilator ramp detectors
     (`dPropofol_CT`, `dRemi_CT`, `INSP - EXP volatile wash-in`, `dVasopressor`, `dVent_Press`, `dPI`).
  3. Horizon-Structured Cross-Attention Temporal Decoder (`HAMv2HorizonDecoder`, `K_h=16` learned
     horizon queries attending over global patches + causal boundary conv states) outputting:
       - Calibrated 21-quantile `MAP` + coherent `SBP > MAP > DBP`
       - 7-quantile `HR` & 4-channel `ECG` (`ST, QRS, RMSSD, PTT`)
       - Minute-by-minute `hypo65_step_logits: [B, H]` (`P(MAP(t+h) < 65)` at EVERY step `h`)
       - Exact `nadir_logits: [B, H]` (probability distribution over WHEN lowest MAP occurs)
       - 9 CDF + step-hazard anchored clinical deterioration alerts (100% consistent with trajectory!)
  4. Anti-Lag & Exact Event-Timing Loss (`_ham_v2_antilag_loss`):
       - Transition-weighted multi-horizon change loss (`3x` weight on real moves `|Delta| >= 8 mmHg`)
       - Anti-Mean-Reversion Residual Skill Loss (`L_antic`: directly optimizes departures beyond
         linear persistence/mean-reversion so lazy right-shifted echoes cannot win!)
       - Multi-scale forward trajectory slope alignment (`5m` & `15m` velocity matching)
       - Exact Event-Timing Loss (`L_timing`: per-step hypo65 BCE + Earth-Mover CDF L1 loss on
         exact time-to-nadir + nadir-value Huber + alert-trajectory consistency)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from swinus_rhythms.metrics import auroc_auprc
from swinus_rhythms.models.swinus_baselines_zs import Q7_LEVELS, evaluate_predictions_full
from swinus_rhythms.models.swinus_edge import EdgeTransformerBlock
from swinus_rhythms.models.swinus_forecaster import (
    HemodynamicGatedDeltaBlock,
    Q21_EXACT,
    Q7_IN_Q21,
    _causal_ffill_map,
    _fredf_deriv_ps_calib_loss,
    _inject_dora_attn,
    _pinball_q21,
    _use_ema_weights,
)
from swinus_rhythms.models.swinus_ham_trend import (
    ALL_BP_COLS,
    ALL_ECG_COLS,
    ECG_LOSS_NORM,
    EVENT_NAMES,
    HAM_TGT_IDX,
    HAM_TGT_NAMES,
    INVASIVE_BP_COLS,
    TGT_FALLBACK,
    TGT_HI,
    TGT_LO,
    TGT_MAX_SC,
    TGT_MIN_SC,
    _fill_variate_for_fm,
    _ham_cdf_event_priors,
    _ham_pairwise_event_rank_loss,
    _last_finite_np,
    _pinball_q7,
    _safe_nan_to_num,
    build_ham_origins,
)
from swinus_rhythms.models.swinus_jepa import RMSNorm
from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, build_optimizer
from swinus_rhythms.splits import EvaluationGate

N_HAM44_CH = 44
N_PREC_CH = 16
N_V2_IN_CH = N_HAM44_CH + N_PREC_CH  # 60 channels (44 raw + 16 causal precursors)
CAUSAL_COLS = tuple(range(24, 44))

# 24-variate foundation-backbone ordering:
#   slots 0..5  = ALL 6 core targets (ROLE_TARGET)
#   slots 6..23 = 18 highest-impact dynamic hemodynamic + causal intervention covariates (ROLE_PAST_COV)
HAM_V2_FM_IDX: tuple[int, ...] = (
    0, 3, 22, 21, 17, 23,               # 0..5:   MAP, HR, ST, QRS, RMSSD, PTT
    1, 2, 4, 6, 7, 10, 14, 15,          # 6..13:  SBP, DBP, SpO2, RESP, EtCO2, NIBP_MAP, ABP_ppv, PPG_amp
    25, 27, 28, 29, 31, 34, 36, 37, 41, 42,  # 14..23: PPF_CT, REMI_CT, MAC, INSP_AG, VASO, BIS, PEEP, PIP, SVV, PERF_PI
)

# Default channel scales for the 20 causal channels (indices 24..43)
CAUSAL_DEFAULT_SC: tuple[float, ...] = (
    20.0, 2.0, 20.0, 3.0, 0.5, 1.0, 1.0, 10.0, 10.0, 5.0,
    15.0, 10.0, 3.0, 6.0, 120.0, 15.0, 1.5, 6.0, 2.0, 8.0,
)


def _causal_despike_channel(x: Tensor, thresh: float) -> tuple[Tensor, Tensor]:
    """Strictly causal 5-tick trimmed-mean despiker (pure min/max/add — ONNX & Rust-WASM native!).

    Replaces single/double-tick catheter flush spikes (`|x[t] - trim3[t]| > thresh`) with NaN-mask=0
    and returns `(clean_x, clean_obs_bool)` without ANY lookahead!
    """
    obs = torch.isfinite(x)
    # Forward-fill causally for sliding window comparison (using 0 fallback if prefix missing)
    x_safe = torch.where(obs, x, torch.zeros_like(x))
    # Build 5 causal lagged copies [t-4, t-3, t-2, t-1, t]
    p4 = F.pad(x_safe, (4, 0))
    o4 = F.pad(obs.float(), (4, 0))
    L = x.shape[-1]
    w0, w1, w2, w3, w4 = p4[:, :L], p4[:, 1 : L + 1], p4[:, 2 : L + 2], p4[:, 3 : L + 3], p4[:, 4 : L + 4]
    m_sum = o4[:, :L] + o4[:, 1 : L + 1] + o4[:, 2 : L + 2] + o4[:, 3 : L + 3] + o4[:, 4 : L + 4]
    # Replace missing neighbors with current x_safe so trimmed mean stays anchored
    c0 = torch.where(o4[:, :L] > 0.5, w0, w4)
    c1 = torch.where(o4[:, 1 : L + 1] > 0.5, w1, w4)
    c2 = torch.where(o4[:, 2 : L + 2] > 0.5, w2, w4)
    c3 = torch.where(o4[:, 3 : L + 3] > 0.5, w3, w4)
    c4 = w4
    s5 = c0 + c1 + c2 + c3 + c4
    mn5 = torch.minimum(torch.minimum(torch.minimum(c0, c1), torch.minimum(c2, c3)), c4)
    mx5 = torch.maximum(torch.maximum(torch.maximum(c0, c1), torch.maximum(c2, c3)), c4)
    trim3 = (s5 - mn5 - mx5) / 3.0
    is_spike = obs & (m_sum >= 3.5) & (torch.abs(x_safe - trim3) > thresh)
    clean_obs = obs & (~is_spike)
    clean_x = torch.where(clean_obs, x_safe, trim3)
    return clean_x, clean_obs


def _causal_diff_k(x: Tensor, obs: Tensor, k: int) -> Tensor:
    """Strictly causal k-step difference `x[t] - x[t-k]`, zeroed when either endpoint missing."""
    L = x.shape[-1]
    if k >= L:
        return torch.zeros_like(x)
    xp = F.pad(x, (k, 0))[:, :L]
    op = F.pad(obs.float(), (k, 0))[:, :L]
    return torch.where((obs > 0.5) & (op > 0.5), x - xp, torch.zeros_like(x))


def _compute_ham44_anchor_scale_and_precursors(
    x44: Tensor,      # [B, 44, L]
    anchors8: Tensor, # [B, 8]
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Causal despiking + per-channel anchor/scale + 16-ch physiological/pharmacodynamic precursor bank.

    Returns:
      x60_norm: [B, 60, L] bounded normalized values (44 raw + 16 causal precursors)
      obs60:    [B, 60, L] float observation masks
      anc44:    [B, 44]
      sd44:     [B, 44]
      tgt_sc6:  [B, 6]
      clean_last_map: [B] causally despiked MAP anchor (immune to arterial flush spikes!)
    """
    B, V, L = x44.shape
    dev = x44.device
    raw = x44.clone()
    obs_raw = torch.isfinite(raw)

    # 1. Strictly causal flush despiking on MAP (ch0), SBP (ch1), DBP (ch2)
    map_c, map_ok = _causal_despike_channel(raw[:, 0, :], 22.0)
    sbp_c, sbp_ok = _causal_despike_channel(raw[:, 1, :], 35.0)
    dbp_c, dbp_ok = _causal_despike_channel(raw[:, 2, :], 20.0)
    raw[:, 0, :] = torch.where(map_ok, map_c, torch.nan)
    raw[:, 1, :] = torch.where(sbp_ok, sbp_c, torch.nan)
    raw[:, 2, :] = torch.where(dbp_ok, dbp_c, torch.nan)
    obs = torch.isfinite(raw)
    obs_f = obs.float()

    # Despiked causal anchor for MAP (last 3 valid ticks median/mean, falls back to anchors8[:, 0])
    last_raw = anchors8[:, 0]
    tail_m = map_c[:, -min(5, L):]
    tail_o = map_ok[:, -min(5, L):].float()
    has_tail = tail_o.sum(dim=-1) >= 1.5
    tail_avg = (tail_m * tail_o).sum(dim=-1) / tail_o.sum(dim=-1).clamp_min(1.0)
    # Only use tail_avg when invasive MAP is active in last 5 ticks (not cuff mode!)
    clean_last_map = torch.where(has_tail, tail_avg, last_raw).clamp(TGT_LO[0], TGT_HI[0])

    # 2. Per-channel anchor & robust scale over all 44 channels
    cnt = obs_f.sum(dim=-1).clamp_min(1.0)
    x_zero = torch.where(obs, raw, torch.zeros_like(raw))
    mean = x_zero.sum(dim=-1) / cnt
    var = (torch.where(obs, (x_zero - mean.unsqueeze(-1)) ** 2, torch.zeros_like(raw))).sum(dim=-1) / cnt
    sd = torch.sqrt(var.clamp_min(0.0) + 1e-6)

    anc44 = mean.clone()
    # For the 20 causal channels, anchor to 0.0 when mostly off (e.g. drug infusions start at 0!)
    anc44[:, 24:34] = 0.0
    anc44[:, 0] = clean_last_map
    anc44[:, 3] = anchors8[:, 1]
    anc44[:, 22] = anchors8[:, 2]
    anc44[:, 21] = anchors8[:, 3]
    anc44[:, 17] = anchors8[:, 4]
    anc44[:, 23] = anchors8[:, 5]
    anc44[:, 1] = anchors8[:, 6]
    anc44[:, 2] = anchors8[:, 7]

    min_sc = torch.ones(V, device=dev, dtype=torch.float32) * 1.0
    max_sc = torch.ones(V, device=dev, dtype=torch.float32) * 50.0
    for k, ci in enumerate(HAM_TGT_IDX):
        min_sc[ci] = TGT_MIN_SC[k]
        max_sc[ci] = TGT_MAX_SC[k]
    for ci, dsc in enumerate(CAUSAL_DEFAULT_SC):
        min_sc[24 + ci] = dsc * 0.25
        max_sc[24 + ci] = dsc * 8.0
    sd44 = torch.maximum(torch.minimum(sd, max_sc[None, :]), min_sc[None, :])
    tgt_sc6 = sd44[:, list(HAM_TGT_IDX)].clamp_min(1e-3)

    # Normalize 44 raw channels with smooth asinh (pure sqrt+log, ONNX & Rust-WASM native!)
    u = ((torch.where(obs, raw, anc44.unsqueeze(-1)) - anc44.unsqueeze(-1)) / sd44.unsqueeze(-1)).clamp(-250.0, 250.0)
    au = torch.abs(u)
    x44_norm = torch.where(obs, torch.sign(u) * torch.log(au + torch.sqrt(au * au + 1.0)), torch.zeros_like(u)).clamp(-6.0, 6.0)

    # 3. 16-Channel Strictly Causal Hemodynamic & Pharmacodynamic Precursor Bank!
    # Forward-fill raw MAP/SBP/DBP/HR causally only where observed within window for smooth velocity ops
    m_v, m_o = x_zero[:, 0, :], obs_f[:, 0, :]
    s_v, s_o = x_zero[:, 1, :], obs_f[:, 1, :]
    d_v, d_o = x_zero[:, 2, :], obs_f[:, 2, :]
    h_v, h_o = x_zero[:, 3, :], obs_f[:, 3, :]
    sc_m = tgt_sc6[:, 0:1].clamp_min(3.0)
    sc_h = tgt_sc6[:, 1:2].clamp_min(3.0)

    map_v3 = (_causal_diff_k(m_v, m_o, 3) / sc_m).clamp(-5.0, 5.0)
    map_v12 = (_causal_diff_k(m_v, m_o, 12) / sc_m).clamp(-5.0, 5.0)
    map_v36 = (_causal_diff_k(m_v, m_o, 36) / sc_m).clamp(-5.0, 5.0)
    map_acc = (map_v3 - 0.25 * map_v12).clamp(-5.0, 5.0)

    hr_v3 = (_causal_diff_k(h_v, h_o, 3) / sc_h).clamp(-5.0, 5.0)
    hr_v12 = (_causal_diff_k(h_v, h_o, 12) / sc_h).clamp(-5.0, 5.0)

    pp_ok = (s_o > 0.5) & (d_o > 0.5)
    pp_norm = torch.where(pp_ok, ((s_v - d_v) - 45.0) / 25.0, torch.zeros_like(m_v)).clamp(-4.0, 4.0)
    si_ok = (h_o > 0.5) & (s_o > 0.5)
    si_norm = torch.where(si_ok, (h_v / s_v.clamp_min(40.0) - 0.70) / 0.30, torch.zeros_like(m_v)).clamp(-4.0, 5.0)
    msi_ok = (h_o > 0.5) & (m_o > 0.5)
    msi_norm = torch.where(msi_ok, (h_v / m_v.clamp_min(30.0) - 1.00) / 0.40, torch.zeros_like(m_v)).clamp(-4.0, 5.0)
    baro_div = (hr_v12 - map_v12).clamp(-5.0, 5.0) * (m_o * h_o)

    # Pharmacodynamic & ventilator step/wash-in precursors (channels 24..43)
    d_ppf = (_causal_diff_k(x_zero[:, 25, :], obs_f[:, 25, :], 12) / 1.5).clamp(-5.0, 5.0)
    d_remi = (_causal_diff_k(x_zero[:, 27, :], obs_f[:, 27, :], 12) / 2.0).clamp(-5.0, 5.0)
    ag_ok = (obs_f[:, 29, :] > 0.5) & (obs_f[:, 30, :] > 0.5)
    ag_grad = torch.where(ag_ok, (x_zero[:, 29, :] - x_zero[:, 30, :]) / 0.8, torch.zeros_like(m_v)).clamp(-5.0, 5.0)
    d_vaso = (_causal_diff_k(x_zero[:, 31, :], obs_f[:, 31, :], 6) / 5.0).clamp(-5.0, 5.0)
    d_vent = (
        _causal_diff_k(x_zero[:, 36, :], obs_f[:, 36, :], 6) / 3.0
        + 0.5 * _causal_diff_k(x_zero[:, 37, :], obs_f[:, 37, :], 6) / 6.0
    ).clamp(-5.0, 5.0)
    d_pi = (_causal_diff_k(x_zero[:, 42, :], obs_f[:, 42, :], 12) / 1.5).clamp(-5.0, 5.0)

    prec16 = torch.stack([
        map_v3, map_v12, map_v36, map_acc,
        hr_v3, hr_v12, pp_norm, si_norm, msi_norm, baro_div,
        d_ppf, d_remi, ag_grad, d_vaso, d_vent, d_pi,
    ], dim=1)  # [B, 16, L]
    prec_obs = torch.stack([
        m_o, m_o, m_o, m_o,
        h_o, h_o, pp_ok.float(), si_ok.float(), msi_ok.float(), m_o * h_o,
        obs_f[:, 25, :], obs_f[:, 27, :], ag_ok.float(), obs_f[:, 31, :],
        torch.maximum(obs_f[:, 36, :], obs_f[:, 37, :]), obs_f[:, 42, :],
    ], dim=1)

    x60 = torch.cat([x44_norm, prec16], dim=1)
    o60 = torch.cat([obs_f, prec_obs], dim=1)
    return x60, o60, anc44, sd44, tgt_sc6, clean_last_map


class HAMv2BoundaryNet(nn.Module):
    """Multi-scale causal dilated 1D ConvNet over ALL 60 channels (44 raw + 16 precursors).

    Outputs BOTH the final causal boundary state `b_last: [B, D]` AND 16 downsampled temporal
    boundary memory tokens `b_mem: [B, 16, D]` for Horizon-Query Cross-Attention!
    """

    def __init__(self, n_ch: int = N_V2_IN_CH, recent_len: int = 128, d_model: int = 256):
        super().__init__()
        self.recent_len = recent_len
        # 60 norm + 60 obs + 6 mod_vec6 + 2 (mode_cuff, log_dt) = 128 channels!
        in_c = 2 * n_ch + 8
        self.in_proj = nn.Conv1d(in_c, d_model, kernel_size=1)
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, dilation=d) for d in (1, 2, 4, 8, 16)
        ])
        self.lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(5)])

    def forward(
        self,
        x60: Tensor,       # [B, 60, L]
        o60: Tensor,       # [B, 60, L]
        mod_vec6: Tensor,  # [B, 6]
        mode_cuff: Tensor, # [B]
        dt_cuff: Tensor,   # [B]
    ) -> tuple[Tensor, Tensor]:
        B, _, L = x60.shape
        rl = min(self.recent_len, L)
        sx = x60[:, :, -rl:]
        so = o60[:, :, -rl:]
        mv = mod_vec6[:, :, None].expand(B, 6, rl)
        mc = mode_cuff[:, None, None].expand(B, 1, rl)
        dt = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, 1, rl)
        h = self.in_proj(torch.cat([sx, so, mv, mc, dt], dim=1))
        for conv, ln in zip(self.convs, self.lns):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            hn = F.gelu(conv(F.pad(h, (pad, 0))))
            h = h + ln(hn.transpose(1, 2)).transpose(1, 2)
        b_last = h[:, :, -1]
        # Downsample recent causal states into 16 clean temporal memory tokens (stride pooling)
        stride = max(1, rl // 16)
        b_mem = h[:, :, -(16 * stride) :: stride].transpose(1, 2)  # [B, <=16, D]
        return b_last, b_mem


class HAMv2HorizonDecoder(nn.Module):
    """Horizon-Structured Cross-Attention Temporal Decoder (`K_h = 16` learned horizon queries).

    100% ONNX opset-17 & pure Rust-WASM native (`Linear`, `LayerNorm`, `MatMul`, `Softmax`, `GELU`,
    `Softplus`). Replaces flat dense projection with dedicated per-horizon cross-attention over
    context memory tokens + exact minute-by-minute `hypo65_step_logits` & `nadir_logits`!
    """

    def __init__(
        self,
        hor_len: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_queries: int = 16,
        drop: float = 0.08,
        smooth_step_pos: bool = True,
        n_fourier: int = 6,
    ):
        super().__init__()
        self.hor_len = hor_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_queries = n_queries
        self.smooth_step_pos = bool(smooth_step_pos)

        self.hor_queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.q_norm = nn.LayerNorm(d_model)
        self.m_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 2, d_model),
        )
        # Fixed linear interpolation basis [K_h, H] mapping 16 horizon tokens -> H fine steps!
        W_up = torch.zeros(n_queries, hor_len, dtype=torch.float32)
        pos = torch.linspace(0.0, float(n_queries - 1), hor_len)
        lo = pos.floor().long().clamp(0, n_queries - 1)
        hi = (lo + 1).clamp(0, n_queries - 1)
        frac = pos - lo.float()
        for h in range(hor_len):
            W_up[lo[h], h] += 1.0 - frac[h]
            W_up[hi[h], h] += frac[h]
        self.register_buffer("W_up", W_up)
        if self.smooth_step_pos:
            # Smooth low-frequency Fourier + linear ramp basis [1, H, 2*K_f + 1]:
            # mathematically eliminates 1-step positional spikes/sinkholes at any single horizon index!
            kf = min(int(n_fourier), max(2, hor_len // 10))
            t_lin = torch.linspace(-1.0, 1.0, hor_len, dtype=torch.float32)
            basis_cols = [t_lin]
            for fk in range(1, kf + 1):
                ang = float(fk) * math.pi * t_lin
                basis_cols.append(torch.sin(ang))
                basis_cols.append(torch.cos(ang))
            basis = torch.stack(basis_cols, dim=-1).unsqueeze(0)  # [1, H, 2*K_f + 1]
            self.register_buffer("step_pos_basis", basis)
            self.step_pos_proj = nn.Linear(basis.shape[-1], d_model)
            nn.init.normal_(self.step_pos_proj.weight, 0.0, 0.015 / math.sqrt(float(basis.shape[-1])))
            nn.init.zeros_(self.step_pos_proj.bias)
            self.step_pos = None
        else:
            self.step_pos = nn.Parameter(torch.randn(1, hor_len, d_model) * 0.015)
            self.step_pos_proj = None

        # Per-step output heads (compact, temporally structured, zero 1.9M flat bottleneck!)
        self.step_norm = nn.LayerNorm(d_model)
        self.map_q21_step = nn.Linear(d_model, 21)
        self.bp_coh_step = nn.Linear(d_model, 2)
        nn.init.zeros_(self.bp_coh_step.weight)
        nn.init.zeros_(self.bp_coh_step.bias)
        self.aux5_q7_step = nn.Linear(d_model, 5 * 7)
        self.hypo65_step_head = nn.Linear(d_model, 1)
        self.nadir_step_head = nn.Linear(d_model, 1)
        # K=8 coherent joint trajectory scenarios (trained with proper multivariate Energy Score
        # to eliminate straight-line marginal-median phase cancellation & preserve real curvature!)
        self.traj_k8_step = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 8),
        )

        self.register_buffer("L_cumsum_21", torch.tril(torch.ones(21, 21, dtype=torch.float32)).T)
        self.register_buffer("L_cumsum_7", torch.tril(torch.ones(7, 7, dtype=torch.float32)).T)

    def get_step_pos(self) -> Tensor:
        """Return smooth `[1, H, D]` horizon step embedding (materializable to `SWH3` `hor_dec.step_pos`)."""
        if self.smooth_step_pos and self.step_pos_proj is not None:
            return self.step_pos_proj(self.step_pos_basis)
        assert self.step_pos is not None
        return self.step_pos

    def decode_step_features(self, mem: Tensor, glob: Tensor) -> Tensor:
        """Cross-attend `K_h = 16` horizon queries over `mem: [B, M, D]` -> `[B, H, D]`."""
        B, M, D = mem.shape
        nh, hd = self.n_heads, self.head_dim
        q_in = self.hor_queries.expand(B, -1, -1) + glob.unsqueeze(1)
        q = self.q_proj(self.q_norm(q_in)).view(B, self.n_queries, nh, hd).transpose(1, 2)
        mn = self.m_norm(mem)
        k = self.k_proj(mn).view(B, M, nh, hd).transpose(1, 2)
        v = self.v_proj(mn).view(B, M, nh, hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(hd)))
        w = torch.softmax(att, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).reshape(B, self.n_queries, D)
        hq = q_in + self.o_proj(ctx)
        hq = hq + self.ffn(self.ffn_norm(hq))
        # Bilinear basis upsample [B, K_h, D] -> [B, H, D] via pure MatMul!
        hs = torch.matmul(hq.transpose(1, 2), self.W_up).transpose(1, 2) + self.get_step_pos()
        return self.step_norm(hs)


class _HAMv2FMHead(nn.Module):
    """Foundation-Model v2 Refinement Head combining FM 6-target quantiles + Horizon Cross-Attention."""

    def __init__(self, hor_len: int, d_refine: int = 256, n_heads: int = 8, smooth_step_pos: bool = True):
        super().__init__()
        self.hor_len = hor_len
        self.hor_dec = HAMv2HorizonDecoder(
            hor_len=hor_len, d_model=d_refine, n_heads=n_heads, n_queries=16, smooth_step_pos=smooth_step_pos,
        )
        self.map_fuse = nn.Sequential(
            nn.Linear(d_refine + 21 + 10, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.map_fuse[-1].weight)
        nn.init.zeros_(self.map_fuse[-1].bias)
        self.bp_coh_head = nn.Sequential(
            nn.Linear(d_refine + 21 + 10, d_refine // 2),
            nn.GELU(),
            nn.Linear(d_refine // 2, 2),
        )
        nn.init.zeros_(self.bp_coh_head[-1].weight)
        nn.init.zeros_(self.bp_coh_head[-1].bias)
        self.aux5_fuse = nn.Sequential(
            nn.Linear(d_refine + 35 + 10, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 35),
        )
        nn.init.zeros_(self.aux5_fuse[-1].weight)
        nn.init.zeros_(self.aux5_fuse[-1].bias)
        self.hypo65_step_fuse = nn.Linear(d_refine + 21 + 3, 1)
        self.nadir_step_fuse = nn.Linear(d_refine + 21 + 3, 1)
        self.event_head = nn.Sequential(
            nn.Linear(d_refine + 7 * 3 + 16, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 9),
        )
        nn.init.zeros_(self.event_head[-1].weight)
        nn.init.zeros_(self.event_head[-1].bias)

    def forward(
        self,
        fm_tgt_q21: Tensor,      # [B, 6, H, 21]
        b_last: Tensor,          # [B, D]
        b_mem: Tensor,           # [B, M, D]
        anchors8: Tensor,        # [B, 8]
        clean_last_map: Tensor,  # [B]
        tgt_sc6: Tensor,         # [B, 6]
        mod_vec6: Tensor,        # [B, 6]
        mode_cuff: Tensor,       # [B]
        dt_cuff: Tensor,         # [B]
    ) -> dict[str, Tensor]:
        B, H = fm_tgt_q21.shape[0], self.hor_len
        dev = fm_tgt_q21.device
        sc_map = tgt_sc6[:, 0:1]
        h_step = self.hor_dec.decode_step_features(b_mem, b_last)  # [B, H, D]

        base_map_rel = ((fm_tgt_q21[:, 0] - clean_last_map[:, None, None]) / sc_map[:, :, None]).clamp(-15.0, 15.0)
        t_pos = torch.linspace(0.0, 1.0, H, device=dev)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(sc_map)[:, :, None].expand(B, H, 1)
        m_feat = mode_cuff[:, None, None].expand(B, H, 1)
        dt_feat = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, H, 1)
        mv_step = mod_vec6.unsqueeze(1).expand(B, H, 6)
        meta10 = torch.cat([mv_step, t_pos, log_sc, m_feat, dt_feat], dim=-1)  # [B, H, 10]

        map_in = torch.cat([h_step, base_map_rel, meta10], dim=-1)
        delta_map = self.map_fuse(map_in) + 0.15 * self.hor_dec.map_q21_step(h_step)
        map_q21 = (clean_last_map[:, None, None] + sc_map[:, :, None] * (base_map_rel + delta_map)).clamp(TGT_LO[0], TGT_HI[0])
        map_q21, _ = torch.sort(map_q21, dim=-1)
        map_q7 = map_q21[:, :, list(Q7_IN_Q21)]
        map_med = map_q21[:, :, 10]

        coh_d = self.bp_coh_head(map_in)
        up_base = torch.log((anchors8[:, 6:7] - clean_last_map[:, None]).clamp(10.0, 120.0))
        dn_base = torch.log((clean_last_map[:, None] - anchors8[:, 7:8]).clamp(8.0, 80.0))
        sbp_med = map_med + torch.exp((up_base + coh_d[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((dn_base + coh_d[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))

        fm_aux5_q7 = fm_tgt_q21[:, 1:6, :, :][:, :, :, list(Q7_IN_Q21)].permute(0, 2, 1, 3)
        anc5 = anchors8[:, 1:6][:, None, :, None]
        sc5 = tgt_sc6[:, 1:6][:, None, :, None]
        aux5_rel = ((fm_aux5_q7 - anc5) / sc5).clamp(-12.0, 12.0)
        aux5_delta = self.aux5_fuse(torch.cat([h_step, aux5_rel.reshape(B, H, 35), meta10], dim=-1)).view(B, H, 5, 7)
        aux5_q7 = anc5 + sc5 * (aux5_rel + aux5_delta)
        aux5_q7, _ = torch.sort(aux5_q7, dim=-1)
        lo5 = torch.tensor(TGT_LO[1:], device=dev, dtype=torch.float32).view(1, 1, 5, 1)
        hi5 = torch.tensor(TGT_HI[1:], device=dev, dtype=torch.float32).view(1, 1, 5, 1)
        aux5_q7 = torch.maximum(torch.minimum(aux5_q7, hi5), lo5)
        hr_q7 = aux5_q7[:, :, 0, :]
        ecg_q7 = aux5_q7[:, :, 1:5, :]

        # Minute-by-minute exact hypo<65 hazard & exact time-to-nadir distribution!
        p_cdf_step = torch.sigmoid((65.0 - map_q21.detach().float()) / 1.5).mean(dim=-1).clamp(0.005, 0.995)
        cdf_step_logit = torch.log(p_cdf_step / (1.0 - p_cdf_step)).to(h_step.dtype)
        q21_norm = ((map_q21 - 65.0) / 15.0).clamp(-4.0, 6.0)
        step_ctx = torch.cat([
            h_step,
            q21_norm,
            t_pos,
            ((clean_last_map - 65.0) / 15.0)[:, None, None].expand(B, H, 1),
            ((map_med - clean_last_map[:, None]) / 10.0).unsqueeze(-1),
        ], dim=-1)
        hypo65_step_logits = cdf_step_logit + self.hypo65_step_fuse(step_ctx).squeeze(-1)
        nadir_logits = (-(map_med - clean_last_map[:, None]) / 4.0) + self.nadir_step_fuse(step_ctx).squeeze(-1)
        tk_raw = self.hor_dec.traj_k8_step(h_step).transpose(1, 2)  # [B, 8, H]
        traj_k8 = (map_med[:, None, :] + sc_map[:, :, None] * tk_raw).clamp(TGT_LO[0], TGT_HI[0])

        # 9 clinical alerts anchored to BOTH quantile CDF AND step-hazard peak (detached so l_ev never distorts quantiles!)
        h_s, h_m = min(30, H), min(90, H)
        mq7_d = map_q7.detach()
        mmed_d = map_med.detach()
        hr7_d = hr_q7.detach()
        ecg7_d = ecg_q7.detach()
        sh_d = hypo65_step_logits.detach()
        s1 = (mq7_d[:, :h_s, :].amin(dim=1) - 65.0) / 10.0
        s2 = (mq7_d[:, :h_m, :].amin(dim=1) - 65.0) / 10.0
        s3 = (mq7_d.amin(dim=1) - 65.0) / 10.0
        sh_max = torch.stack([
            sh_d[:, :h_s].amax(dim=1),
            sh_d[:, :h_m].amax(dim=1),
            sh_d.amax(dim=1),
        ], dim=-1).clamp(-6.0, 6.0)
        ev_anc = torch.cat([
            torch.stack([
                (clean_last_map - 65.0) / 10.0,
                (clean_last_map - 60.0) / 10.0,
                sc_map.squeeze(-1) / 10.0,
                (mmed_d.amin(dim=1) - clean_last_map) / 10.0,
                (hr7_d[:, :, 3].amax(dim=1) - 110.0) / 15.0,
                (50.0 - hr7_d[:, :, 3].amin(dim=1)) / 15.0,
                (torch.abs(ecg7_d[:, :, 0, 3] - anchors8[:, 2:3]).amax(dim=1) - 0.10) / 0.10,
            ], dim=-1),
            mod_vec6,
            sh_max,
        ], dim=-1)  # [B, 16]
        ev_res = self.event_head(torch.cat([b_last, s1, s2, s3, ev_anc], dim=-1))
        event_logits = _ham_cdf_event_priors(map_q21, hr_q7, ecg_q7[:, :, 0, :], anchors8[:, 2], H) + ev_res

        return {
            "q21": map_q21,
            "q7": map_q7,
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_q7[:, :, 3],
            "hr_q7": hr_q7,
            "ecg_q7": ecg_q7,
            "scale": sc_map.squeeze(-1),
            "clean_last_map": clean_last_map,
            "hypo65_step_logits": hypo65_step_logits,
            "nadir_logits": nadir_logits,
            "traj_k8": traj_k8,
            "event_logits": event_logits,
            "hypo_logits": event_logits[:, :6],
        }


class SwinusHAMv2Timestral(nn.Module):
    """`swinus-ham-v2-209m`: Apache-2.0 Timestral-209M (24-variate causal) + 60-ch BoundaryNet + HorizonDecoder."""

    def __init__(self, backbone: nn.Module, hor_len: int, recent_len: int = 128, d_refine: int = 256, smooth_step_pos: bool = True):
        super().__init__()
        self.backbone = backbone
        self.hor_len = hor_len
        self.ps = int(backbone.config.patch_size)
        self.horizon_patches = math.ceil(hor_len / self.ps)
        q_src = np.asarray(backbone.config.quantile_knots, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))
        self.boundary_net = HAMv2BoundaryNet(n_ch=N_V2_IN_CH, recent_len=recent_len, d_model=d_refine)
        self.head = _HAMv2FMHead(hor_len=hor_len, d_refine=d_refine, smooth_step_pos=smooth_step_pos)

    def forward(self, x44: Tensor, mod_vec6: Tensor, anchors8: Tensor, mode_cuff: Tensor, dt_cuff: Tensor) -> dict[str, Tensor]:
        from timestral.forecaster import pad_to_patch
        from timestral.model import ROLE_PAST_COV, ROLE_TARGET

        B, _, L = x44.shape
        dev = x44.device
        x60, o60, _, _, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
        rows_l, mask_l = [], []
        for k, ci in enumerate(HAM_V2_FM_IDX):
            if k < 6:
                anc_k = clean_last_map if k == 0 else anchors8[:, k]
                vf = _fill_variate_for_fm(x44[:, ci, :], anc_k, min_amp=(0.01 if k == 2 else 0.05))
                ob = torch.isfinite(vf)
                rows_l.append(torch.where(ob, vf, anc_k[:, None]))
                mask_l.append(ob)
            else:
                ob = torch.isfinite(x44[:, ci, :])
                rows_l.append(torch.where(ob, x44[:, ci, :].clamp(-1000.0, 1000.0), torch.zeros_like(x44[:, ci, :])))
                mask_l.append(ob)
        rows = torch.stack(rows_l, dim=1)  # [B, 24, L]
        mask = torch.stack(mask_l, dim=1)
        rows, mask = pad_to_patch(rows, mask, self.ps)
        V = rows.shape[1]
        gids = torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(V)
        roles = [ROLE_TARGET] * 6 + [ROLE_PAST_COV] * (V - 6)
        rids = torch.tensor(roles, dtype=torch.long, device=dev).repeat(B)

        q_all = self.backbone.predict_block(rows.reshape(B * V, -1), mask.reshape(B * V, -1), gids, self.horizon_patches, role_ids=rids)
        q_bv = q_all.view(B, V, -1, q_all.shape[-1])[:, :, : self.hor_len, :].float()
        fm_tgt_q21 = _safe_nan_to_num(q_bv[:, :6, :, :][:, :, :, self.idx_q21], nan=0.0, posinf=400.0, neginf=-5.0)

        b_last, b_mem = self.boundary_net(x60, o60, mod_vec6, mode_cuff, dt_cuff)
        return self.head(fm_tgt_q21, b_last, b_mem, anchors8, clean_last_map, tgt_sc6, mod_vec6, mode_cuff, dt_cuff)


class SwinusHAMv2Chronos3DoRA(nn.Module):
    """`swinus-ham-v2-1.5b`: Chronos-3-Large 1.5B DoRA (dora_start=2, 24-variate causal) + HorizonDecoder."""

    def __init__(self, backbone: nn.Module, hor_len: int, recent_len: int = 128, d_refine: int = 256, smooth_step_pos: bool = True):
        super().__init__()
        self.backbone = backbone
        self.hor_len = hor_len
        self.out_patch = int(backbone.chronos_config.output_patch_size)
        self.num_output_patches = math.ceil(hor_len / self.out_patch)
        q_src = np.asarray(backbone.chronos_config.quantiles, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))
        self.boundary_net = HAMv2BoundaryNet(n_ch=N_V2_IN_CH, recent_len=recent_len, d_model=d_refine)
        self.head = _HAMv2FMHead(hor_len=hor_len, d_refine=d_refine, smooth_step_pos=smooth_step_pos)

    def forward(self, x44: Tensor, mod_vec6: Tensor, anchors8: Tensor, mode_cuff: Tensor, dt_cuff: Tensor) -> dict[str, Tensor]:
        B, _, L = x44.shape
        x60, o60, _, _, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
        fm_list = []
        for k, ci in enumerate(HAM_V2_FM_IDX):
            if k < 6:
                anc_k = clean_last_map if k == 0 else anchors8[:, k]
                fm_list.append(_fill_variate_for_fm(x44[:, ci, :], anc_k, min_amp=(0.01 if k == 2 else 0.05)))
            else:
                v_cov = x44[:, ci, :]
                fm_list.append(torch.where(torch.isfinite(v_cov), v_cov.clamp(-1000.0, 1000.0), v_cov))
        raw_fm = torch.stack(fm_list, dim=1)  # [B, 24, L]
        V = raw_fm.shape[1]
        gids = torch.arange(B, device=x44.device, dtype=torch.long).repeat_interleave(V)
        out_c3 = self.backbone(context=raw_fm.reshape(B * V, L), group_ids=gids, num_output_patches=self.num_output_patches)
        qp = out_c3.quantile_preds[:, :, : self.hor_len].float().permute(0, 2, 1).view(B, V, self.hor_len, -1)
        fm_tgt_q21 = _safe_nan_to_num(qp[:, :6, :, :][:, :, :, self.idx_q21], nan=0.0, posinf=400.0, neginf=-5.0)

        b_last, b_mem = self.boundary_net(x60, o60, mod_vec6, mode_cuff, dt_cuff)
        return self.head(fm_tgt_q21, b_last, b_mem, anchors8, clean_last_map, tgt_sc6, mod_vec6, mode_cuff, dt_cuff)


class SwinusHAMv2Edge(nn.Module):
    """`swinus-ham-v2-edge-14m` (`SWH3`): Zero-Lag Pure-Rust WASM & INT8 ONNX Browser Model!

    100% standard ops (`Conv1d`, `Linear`, `LayerNorm`, `GELU`, `MatMul`, `Softmax`, `Softplus`;
    ZERO `torch.sort`, ZERO `aten::asinh`). Combines causal arterial despiking + 60-channel
    precursor bank + Patch Transformer + 128-step Dilated Boundary Conv + Horizon Cross-Attention!
    """

    def __init__(
        self,
        ctx_len: int = 720,
        hor_len: int = 180,
        patch_len: int = 12,
        d_model: int = 256,
        depth: int = 5,
        n_heads: int = 8,
        recent_len: int = 128,
        drop: float = 0.06,
        smooth_step_pos: bool = True,
    ):
        super().__init__()
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_len = patch_len
        self.recent_len = min(recent_len, ctx_len)

        # Stream 1: Patch Transformer over ALL 60 channels (44 raw + 16 causal precursors)
        self.patch_in = nn.Sequential(
            nn.Linear(2 * N_V2_IN_CH * patch_len + 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        n_patches = math.ceil(ctx_len / patch_len)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.blocks = nn.ModuleList([EdgeTransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)

        # Stream 2: Lossless 128-step Causal Dilated Boundary Conv
        self.boundary_net = HAMv2BoundaryNet(n_ch=N_V2_IN_CH, recent_len=self.recent_len, d_model=d_model)

        # Fusion -> Horizon Cross-Attention Decoder (replaces flat 1.9M dense head!)
        self.glob_fuse = nn.Sequential(
            nn.Linear(2 * d_model + 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.hor_dec = HAMv2HorizonDecoder(
            hor_len=hor_len, d_model=d_model, n_heads=n_heads, n_queries=16, drop=drop,
            smooth_step_pos=smooth_step_pos,
        )
        self.event_head = nn.Linear(d_model + 16, 9)
        nn.init.zeros_(self.event_head.weight)
        nn.init.zeros_(self.event_head.bias)

        self.register_buffer("lo5_buf", torch.tensor(TGT_LO[1:], dtype=torch.float32).view(1, 1, 5, 1))
        self.register_buffer("hi5_buf", torch.tensor(TGT_HI[1:], dtype=torch.float32).view(1, 1, 5, 1))

    def forward_onnx_tensors(
        self,
        x44: Tensor,       # [B, 44, L]
        mod_vec6: Tensor,  # [B, 6]
        anchors8: Tensor,  # [B, 8]
        mode_cuff: Tensor, # [B]
        dt_cuff: Tensor,   # [B]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, _, L = x44.shape
        x60, o60, _, _, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
        sc_map = tgt_sc6[:, 0:1]

        # Stream 1: Patch Transformer
        P = self.patch_len
        pad_l = (P - (L % P)) % P
        xl_p = F.pad(x60, (pad_l, 0)) if pad_l > 0 else x60
        om_p = F.pad(o60, (pad_l, 0)) if pad_l > 0 else o60
        N = xl_p.shape[-1] // P
        mv_p = mod_vec6[:, None, :].expand(B, N, 6)
        mc_p = mode_cuff[:, None, None].expand(B, N, 1)
        dt_p = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, N, 1)
        p_in = torch.cat([
            xl_p.view(B, N_V2_IN_CH, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            om_p.view(B, N_V2_IN_CH, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            mv_p, mc_p, dt_p,
        ], dim=-1)
        tok = self.patch_in(p_in) + self.pos_emb[:, :N, :]
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        g_tok = 0.5 * (tok[:, -1, :] + tok.mean(dim=1))

        # Stream 2: Causal Boundary Conv + Temporal Memory
        b_last, b_mem = self.boundary_net(x60, o60, mod_vec6, mode_cuff, dt_cuff)
        glob = self.glob_fuse(torch.cat([g_tok, b_last, mod_vec6, mode_cuff[:, None], torch.log(sc_map)], dim=-1))

        # Horizon-Structured Cross-Attention over BOTH patch tokens & boundary states!
        mem = torch.cat([tok, b_mem], dim=1)  # [B, N + 16, D]
        hs = self.hor_dec.decode_step_features(mem, glob)  # [B, H, D]

        # Non-crossing MAP q21 via lower-triangular MatMul (ZERO torch.sort!)
        rq21 = self.hor_dec.map_q21_step(hs)  # [B, H, 21]
        inc21 = torch.cat([rq21[:, :, :1], F.softplus(rq21[:, :, 1:] - 1.5) * 0.25], dim=-1)
        rel21 = torch.matmul(inc21, self.hor_dec.L_cumsum_21)
        rel21 = rel21 - rel21[:, :, 10:11] + rq21[:, :, 10:11] * 0.25  # direct median freedom!
        map_q21 = (clean_last_map[:, None, None] + sc_map[:, :, None] * rel21).clamp(TGT_LO[0], TGT_HI[0])
        map_med = map_q21[:, :, 10]

        coh_d = self.hor_dec.bp_coh_step(hs)
        up_base = torch.log((anchors8[:, 6:7] - clean_last_map[:, None]).clamp(10.0, 120.0))
        dn_base = torch.log((clean_last_map[:, None] - anchors8[:, 7:8]).clamp(8.0, 80.0))
        sbp_med = map_med + torch.exp((up_base + coh_d[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((dn_base + coh_d[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))

        rq5 = self.hor_dec.aux5_q7_step(hs).view(B, self.hor_len, 5, 7)
        inc5 = torch.cat([rq5[:, :, :, :1], F.softplus(rq5[:, :, :, 1:] - 1.2) * 0.35], dim=-1)
        rel5 = torch.matmul(inc5, self.hor_dec.L_cumsum_7)
        rel5 = rel5 - rel5[:, :, :, 3:4] + rq5[:, :, :, 3:4] * 0.25
        anc5 = anchors8[:, 1:6][:, None, :, None]
        sc5 = tgt_sc6[:, 1:6][:, None, :, None]
        aux5_q7 = torch.maximum(torch.minimum(anc5 + sc5 * rel5, self.hi5_buf), self.lo5_buf)
        hr_q7 = aux5_q7[:, :, 0, :]
        ecg_q7 = aux5_q7[:, :, 1:5, :]

        # Minute-by-minute hypo65 hazard & exact time-to-nadir logits
        p_cdf_step = torch.sigmoid((65.0 - map_q21.detach().float()) / 1.5).mean(dim=-1).clamp(0.005, 0.995)
        cdf_step_logit = torch.log(p_cdf_step / (1.0 - p_cdf_step)).to(hs.dtype)
        hypo65_step_logits = cdf_step_logit + self.hor_dec.hypo65_step_head(hs).squeeze(-1)
        nadir_logits = (-(map_med - clean_last_map[:, None]) / 4.0) + self.hor_dec.nadir_step_head(hs).squeeze(-1)
        tk_raw = self.hor_dec.traj_k8_step(hs).transpose(1, 2)  # [B, 8, H]
        traj_k8 = (map_med[:, None, :] + sc_map[:, :, None] * tk_raw).clamp(TGT_LO[0], TGT_HI[0])

        h_s, h_m = min(30, self.hor_len), min(90, self.hor_len)
        mmed_d = map_med.detach()
        hr7_d = hr_q7.detach()
        ecg7_d = ecg_q7.detach()
        sh_d = hypo65_step_logits.detach()
        sh_max = torch.stack([
            sh_d[:, :h_s].amax(dim=1),
            sh_d[:, :h_m].amax(dim=1),
            sh_d.amax(dim=1),
        ], dim=-1).clamp(-6.0, 6.0)
        ev_anc = torch.cat([
            torch.stack([
                (clean_last_map - 65.0) / 10.0,
                (clean_last_map - 60.0) / 10.0,
                sc_map.squeeze(-1) / 10.0,
                (mmed_d.amin(dim=1) - clean_last_map) / 10.0,
                (hr7_d[:, :, 3].amax(dim=1) - 110.0) / 15.0,
                (50.0 - hr7_d[:, :, 3].amin(dim=1)) / 15.0,
                (torch.abs(ecg7_d[:, :, 0, 3] - anchors8[:, 2:3]).amax(dim=1) - 0.10) / 0.10,
            ], dim=-1),
            mod_vec6,
            sh_max,
        ], dim=-1)
        event_logits = _ham_cdf_event_priors(map_q21, hr_q7, ecg_q7[:, :, 0, :], anchors8[:, 2], self.hor_len) + self.event_head(torch.cat([glob, ev_anc], dim=-1))
        return map_q21, sbp_med, dbp_med, hr_q7, ecg_q7, event_logits, hypo65_step_logits, nadir_logits, traj_k8

    def forward(self, x44: Tensor, mod_vec6: Tensor, anchors8: Tensor, mode_cuff: Tensor, dt_cuff: Tensor) -> dict[str, Tensor]:
        _, _, _, _, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
        map_q21, sbp_med, dbp_med, hr_q7, ecg_q7, event_logits, hypo65_step_logits, nadir_logits, traj_k8 = self.forward_onnx_tensors(
            x44, mod_vec6, anchors8, mode_cuff, dt_cuff
        )
        return {
            "q21": map_q21,
            "q7": map_q21[:, :, list(Q7_IN_Q21)],
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_q7[:, :, 3],
            "hr_q7": hr_q7,
            "ecg_q7": ecg_q7,
            "scale": tgt_sc6[:, 0],
            "clean_last_map": clean_last_map,
            "hypo65_step_logits": hypo65_step_logits,
            "nadir_logits": nadir_logits,
            "traj_k8": traj_k8,
            "event_logits": event_logits,
            "hypo_logits": event_logits[:, :6],
        }


class SwinusHAMv2Dataset(Dataset):
    """Any-subset 44-channel causal dataset with anti-lag turning-point & causal-step importance sampling."""

    def __init__(
        self,
        store_dir: Path,
        split: str,
        ctx_len: int,
        hor_len: int,
        stride: int,
        max_origins_per_rec: int = 24,
        mode: str = "any_subset",  # any_subset | inv_causal | inv_vitals_only | cuff_ecg | ecg_only | bp_no_ecg
        cuff_interval_steps: int = 90,
        origin_ctx_len: int | None = None,
        gate: EvaluationGate | None = None,
        seed: int = 2026,
    ):
        super().__init__()
        (gate or EvaluationGate(test_locked=True)).check_allowed(split)
        self.store_dir = Path(store_dir)
        self.split = split
        self.ctx_len = int(ctx_len)
        self.origin_ctx_len = int(origin_ctx_len) if (origin_ctx_len and origin_ctx_len > 0) else self.ctx_len
        self.hor_len = int(hor_len)
        self.mode = mode
        self.cuff_interval_steps = int(cuff_interval_steps)
        self.is_train = (split == "train")
        self.seed = int(seed)

        self.series = np.load(self.store_dir / f"series_{split}.npy", mmap_mode="r")
        self.n_ch_store = int(self.series.shape[1])
        if self.n_ch_store not in (24, 44):
            raise ValueError(f"Expected 24 or 44 channels in {store_dir}, got {self.n_ch_store}")
        self.offsets = np.load(self.store_dir / f"offsets_{split}.npy")
        self.records: list[dict[str, Any]] = json.loads((self.store_dir / f"records_{split}.json").read_text())

        subj_list = sorted({r["subject_id"] for r in self.records})
        s2p = {s: i for i, s in enumerate(subj_list)}
        self.rec_pids = np.asarray([s2p[r["subject_id"]] for r in self.records], dtype=np.int64)

        allow_ecg = self.is_train
        tag = "tr" if allow_ecg else "ev"
        cache_p = self.store_dir / f"origins_hamv2_{tag}_{split}_L{self.origin_ctx_len}_H{hor_len}_S{stride}_M{max_origins_per_rec}.npy"
        if cache_p.exists():
            self.origins = np.load(cache_p)
        else:
            self.origins = build_ham_origins(
                self.series, self.offsets, self.origin_ctx_len, hor_len, stride,
                max_origins_per_rec=max_origins_per_rec, allow_ecg_only_records=allow_ecg,
            )
            try:
                tmp = cache_p.with_name(cache_p.name + f".tmp.{id(self)}.npy")
                np.save(tmp, self.origins)
                tmp.replace(cache_p)
            except OSError:
                pass

    def __len__(self) -> int:
        return int(len(self.origins))

    def patient_importance_weights(
        self,
        patient_alpha: float = 0.5,
        vol_boost: float = 0.6,
        hypo_onset_boost: float = 1.8,
        turning_point_boost: float = 1.4,
        causal_step_boost: float = 1.2,
    ) -> np.ndarray:
        N = len(self.origins)
        if N == 0:
            return np.zeros(0, dtype=np.float64)
        pids = self.rec_pids[self.origins[:, 0]]
        _, inv, cnts = np.unique(pids, return_inverse=True, return_counts=True)
        w = (1.0 / np.maximum(cnts[inv], 1.0)) ** float(patient_alpha)

        rec_ids = self.origins[:, 0]
        rel_ts = self.origins[:, 1]
        abs_starts = self.offsets[rec_ids] + rel_ts
        step_s = max(1, self.hor_len // 15)
        rel_h = np.arange(0, self.hor_len, step_s, dtype=np.int64)
        idx = np.minimum(abs_starts[:, None] + rel_h[None, :], (self.offsets[rec_ids + 1] - 1)[:, None])
        map_col = np.asarray(self.series[:, 0])
        y_sub = map_col[idx]
        t_now = np.maximum(self.offsets[rec_ids], abs_starts - 1)
        t_past = np.maximum(self.offsets[rec_ids], abs_starts - max(6, self.hor_len // 3))
        last_m = map_col[t_now]
        past_m = map_col[t_past]
        ok = np.isfinite(y_sub) & np.isfinite(last_m)[:, None]
        diff = np.where(ok, np.abs(y_sub - last_m[:, None]), 0.0)
        vol = diff.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)

        mult = np.ones(N, dtype=np.float64)
        mult += float(vol_boost) * np.clip(vol / 8.0, 0.0, 2.5)
        y_min = np.where(ok, y_sub, 1e9).min(axis=1)
        is_o65 = (last_m >= 68.0) & (y_min < 65.0)
        is_o60 = (last_m >= 65.0) & (y_min < 60.0)
        mult += float(hypo_onset_boost) * (is_o65.astype(np.float64) + is_o60.astype(np.float64))

        # Turning-point boost: future median change reverses or strongly exceeds past slope!
        fut_mid = y_sub[:, min(y_sub.shape[1] - 1, max(1, y_sub.shape[1] // 2))]
        ok_tp = np.isfinite(fut_mid) & np.isfinite(last_m) & np.isfinite(past_m)
        dy_fut = np.where(ok_tp, fut_mid - last_m, 0.0)
        dy_past = np.where(ok_tp, last_m - past_m, 0.0)
        is_turn = ok_tp & (np.abs(dy_fut) >= 8.0) & ((dy_fut * dy_past < 0.0) | (np.abs(dy_fut) > 1.5 * np.abs(dy_past) + 4.0))
        mult += float(turning_point_boost) * is_turn.astype(np.float64)

        # Causal intervention step boost: drug TCI / MAC / vasopressor / PEEP changed right before origin!
        if self.n_ch_store >= 44 and causal_step_boost > 0.0:
            t_pre = np.maximum(self.offsets[rec_ids], abs_starts - 18)
            step_hit = np.zeros(N, dtype=bool)
            for ci, thr in [(25, 0.3), (27, 0.5), (28, 0.15), (31, 0.5), (36, 1.5), (42, 0.5)]:
                col = np.asarray(self.series[:, ci])
                v1, v0 = col[t_now], col[t_pre]
                step_hit |= np.isfinite(v1) & np.isfinite(v0) & (np.abs(v1 - v0) >= thr)
            mult += float(causal_step_boost) * step_hit.astype(np.float64)

        w = w * mult
        return w / max(float(w.sum()), 1e-12)

    def _apply_cuff_mask(self, ctx: np.ndarray, idx: int) -> tuple[np.ndarray, float, float]:
        L = ctx.shape[0]
        out = ctx.copy()
        if self.is_train:
            rng = np.random.default_rng()
            base = max(3, self.cuff_interval_steps)
            cands = sorted({max(2, int(round(base * m))) for m in (0.33, 0.67, 1.0, 1.33, 2.0)})
            interval = int(rng.choice(cands))
            phase = int(rng.integers(0, max(1, interval)))
        else:
            rng = np.random.default_rng(self.seed + idx)
            interval = max(1, self.cuff_interval_steps)
            phase = int(rng.integers(0, interval))

        cuff_pos = np.arange(phase, L, interval, dtype=np.int64)
        map_fin = np.flatnonzero(np.isfinite(ctx[:, 0]))
        valid_ticks = [p for p in cuff_pos if np.isfinite(ctx[p, 0])]
        if not valid_ticks and len(map_fin) > 0:
            target_p = max(0, L - 1 - phase)
            valid_ticks = [int(map_fin[np.argmin(np.abs(map_fin - target_p))])]

        out[:, list(INVASIVE_BP_COLS)] = np.nan
        last_cuff_t = -1
        last_cuff_map = float("nan")
        for p in valid_ticks:
            out[p, 0] = ctx[p, 0]
            out[p, 1] = ctx[p, 1]
            out[p, 2] = ctx[p, 2]
            out[p, 10] = ctx[p, 0]
            out[p, 11] = ctx[p, 1]
            out[p, 12] = ctx[p, 2]
            last_cuff_t = p
            last_cuff_map = float(ctx[p, 0])

        for c in (10, 11, 12):
            v = out[:, c]
            fin = np.isfinite(v)
            if np.any(fin):
                fi = np.where(fin, np.arange(L), 0)
                np.maximum.accumulate(fi, out=fi)
                first = int(np.flatnonzero(fin)[0])
                v[first:] = v[fi[first:]]
                out[:, c] = v

        dt_steps = float((L - 1 - last_cuff_t) if last_cuff_t >= 0 else L)
        return out, last_cuff_map, dt_steps

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        rec_i, rel_t = int(self.origins[idx, 0]), int(self.origins[idx, 1])
        a = int(self.offsets[rec_i])
        start_rel = max(0, rel_t - self.ctx_len)
        seg_raw = np.array(self.series[a + start_rel : a + rel_t], dtype=np.float32)
        fut_raw = np.array(self.series[a + rel_t : a + rel_t + self.hor_len], dtype=np.float32)

        # Pad to 44 channels seamlessly even if reading a 24-channel store!
        ctx_raw = np.full((self.ctx_len, N_HAM44_CH), np.nan, dtype=np.float32)
        ctx_raw[self.ctx_len - seg_raw.shape[0] :, : self.n_ch_store] = seg_raw
        ctx_raw[:, 3] = np.where(np.isfinite(ctx_raw[:, 3]), ctx_raw[:, 3], ctx_raw[:, 16])
        fut_hr = np.where(np.isfinite(fut_raw[:, 3]), fut_raw[:, 3], fut_raw[:, 16])

        has_raw_map = bool(np.isfinite(ctx_raw[:, 0]).sum() >= 3)
        has_raw_ecg = bool(np.isfinite(ctx_raw[:, 16]).sum() >= 3 or np.isfinite(ctx_raw[:, 22]).sum() >= 3)

        if self.mode == "any_subset" and self.is_train:
            r = float(np.random.rand())
            if not has_raw_map:
                eff_mode = "ecg_only"
            elif r < 0.34:
                eff_mode = "inv_causal"
            elif r < 0.64:
                eff_mode = "cuff_ecg"
            elif r < 0.78 and has_raw_ecg:
                eff_mode = "ecg_only"
            elif r < 0.92:
                eff_mode = "bp_no_ecg"
            else:
                eff_mode = "minimal_ward"
        else:
            eff_mode = "inv_causal" if self.mode == "any_subset" else self.mode

        dt_cuff = 0.0
        mode_cuff = 0.0
        if eff_mode == "inv_causal":
            ctx_use = ctx_raw.copy()
            anc_map = _last_finite_np(ctx_use[:, 0], 80.0)
        elif eff_mode == "inv_vitals_only":
            ctx_use = ctx_raw.copy()
            ctx_use[:, list(CAUSAL_COLS)] = np.nan
            anc_map = _last_finite_np(ctx_use[:, 0], 80.0)
        elif eff_mode == "cuff_ecg":
            ctx_use, anc_map, dt_cuff = self._apply_cuff_mask(ctx_raw, idx)
            if not np.isfinite(anc_map):
                anc_map = _last_finite_np(ctx_raw[:, 0], 80.0)
            mode_cuff = 1.0
        elif eff_mode == "ecg_only":
            ctx_use = ctx_raw.copy()
            ctx_use[:, list(ALL_BP_COLS)] = np.nan
            anc_map = 80.0
            dt_cuff = float(self.ctx_len)
            mode_cuff = 1.0
        elif eff_mode == "bp_no_ecg":
            ctx_use = ctx_raw.copy()
            ctx_use[:, list(ALL_ECG_COLS)] = np.nan
            anc_map = _last_finite_np(ctx_use[:, 0], 80.0)
        else:  # minimal_ward
            ctx_use, anc_map, dt_cuff = self._apply_cuff_mask(ctx_raw, idx)
            if float(np.random.rand()) < 0.45:
                ctx_use[:, list(ALL_BP_COLS)] = np.nan
                anc_map = 80.0
                dt_cuff = float(self.ctx_len)
            if float(np.random.rand()) < 0.50:
                ctx_use[:, list(ALL_ECG_COLS)] = np.nan
            ctx_use[:, list(CAUSAL_COLS)] = np.nan
            if not np.isfinite(anc_map):
                anc_map = 80.0
            mode_cuff = 1.0

        # Train-only causal-channel dropout (35% full drop + 20% partial drop) so model shines WITH or WITHOUT pumps/vent!
        if self.is_train:
            if float(np.random.rand()) < 0.35:
                ctx_use[:, list(CAUSAL_COLS)] = np.nan
            elif float(np.random.rand()) < 0.25:
                for cc in CAUSAL_COLS:
                    if float(np.random.rand()) < 0.30:
                        ctx_use[:, cc] = np.nan

        has_abp = 1.0 if (mode_cuff < 0.5 and np.isfinite(ctx_use[:, 0]).sum() >= 3) else 0.0
        has_cuff = 1.0 if (np.isfinite(ctx_use[:, 0]).sum() >= 1 or np.isfinite(ctx_use[:, 10]).sum() >= 1) else 0.0
        has_ecg = 1.0 if (np.isfinite(ctx_use[:, 16]).sum() >= 2 or np.isfinite(ctx_use[:, 22]).sum() >= 2) else 0.0
        has_ppg = 1.0 if np.isfinite(ctx_use[:, 15]).sum() >= 2 else 0.0
        has_rs = 1.0 if (np.isfinite(ctx_use[:, 4]).sum() >= 2 or np.isfinite(ctx_use[:, 6]).sum() >= 2) else 0.0
        has_causal = 1.0 if np.isfinite(ctx_use[:, 24:44]).sum() >= 4 else 0.0
        mod_vec6 = np.array([has_abp, has_cuff, has_ecg, has_ppg, has_rs, has_causal], dtype=np.float32)

        # Recent 30-min causal baseline MAP (for within-batch anti-mean-reversion residual loss!)
        cm = ctx_use[:, 0]
        cm_fin = cm[np.isfinite(cm)]
        rec_win = min(len(cm_fin), max(6, min(180, self.ctx_len // 2)))
        recent_map_mean = float(np.mean(cm_fin[-rec_win:])) if rec_win > 0 else float(anc_map)

        anc_sbp = _last_finite_np(ctx_use[:, 1], anc_map + 35.0)
        anc_dbp = _last_finite_np(ctx_use[:, 2], anc_map - 20.0)
        anc_hr = float(np.clip(_last_finite_np(ctx_use[:, 3], 76.0), 30.0, 220.0))
        anc_st = float(np.clip(_last_finite_np(ctx_use[:, 22], 0.0), -1.0, 1.0))
        anc_qrs = float(np.clip(_last_finite_np(ctx_use[:, 21], 90.0), 50.0, 200.0))
        anc_rmssd = float(np.clip(_last_finite_np(ctx_use[:, 17], 30.0), 4.0, 250.0))
        anc_ptt = float(np.clip(_last_finite_np(ctx_use[:, 23], 190.0), 80.0, 380.0))
        anchors8 = np.array([anc_map, anc_hr, anc_st, anc_qrs, anc_rmssd, anc_ptt, anc_sbp, anc_dbp], dtype=np.float32)

        y_6 = np.stack([
            fut_raw[:, 0], fut_hr, fut_raw[:, 22], fut_raw[:, 21], fut_raw[:, 17], fut_raw[:, 23],
        ], axis=-1).astype(np.float32)
        y_6_mask = np.isfinite(y_6).astype(np.float32)
        y_6_clean = np.where(np.isfinite(y_6), y_6, 0.0).astype(np.float32)

        y_bp2 = fut_raw[:, 1:3].copy()
        y_bp2_mask = np.isfinite(y_bp2).astype(np.float32)
        y_bp2_clean = np.where(np.isfinite(y_bp2), y_bp2, 0.0).astype(np.float32)

        ev_y = np.zeros(9, dtype=np.float32)
        ev_m = np.zeros(9, dtype=np.float32)
        h_s, h_m = min(30, self.hor_len), min(90, self.hor_len)
        ym_map = fut_raw[:, 0]
        ok_map = np.isfinite(ym_map)
        for ti, thr in enumerate((65.0, 60.0)):
            for hi, h_end in enumerate((h_s, h_m, self.hor_len)):
                seg_m = ym_map[:h_end]
                sok = ok_map[:h_end]
                if int(sok.sum()) >= max(3, h_end // 4):
                    ev_m[ti * 3 + hi] = 1.0
                    ev_y[ti * 3 + hi] = 1.0 if int(np.sum(seg_m[sok] < thr)) >= 2 else 0.0
        ok_hr = np.isfinite(fut_hr)
        if int(ok_hr.sum()) >= max(3, self.hor_len // 4):
            ev_m[6] = 1.0
            ev_y[6] = 1.0 if int(np.sum(fut_hr[ok_hr] > 110.0)) >= 2 else 0.0
            ev_m[7] = 1.0
            ev_y[7] = 1.0 if int(np.sum(fut_hr[ok_hr] < 50.0)) >= 2 else 0.0
        ok_st = np.isfinite(fut_raw[:, 22])
        if bool(np.isfinite(ctx_raw[:, 22]).sum() >= 2) and int(ok_st.sum()) >= max(4, self.hor_len // 5):
            ev_m[8] = 1.0
            ev_y[8] = 1.0 if int(np.sum(np.abs(fut_raw[:, 22][ok_st] - anc_st) >= 0.10)) >= 2 else 0.0

        return {
            "x44": torch.from_numpy(ctx_use.T.copy()),
            "mod_vec6": torch.from_numpy(mod_vec6),
            "anchors8": torch.from_numpy(anchors8),
            "recent_map_mean": torch.tensor(recent_map_mean, dtype=torch.float32),
            "mode_cuff": torch.tensor(mode_cuff, dtype=torch.float32),
            "dt_cuff": torch.tensor(dt_cuff, dtype=torch.float32),
            "y_6": torch.from_numpy(y_6_clean),
            "y_6_mask": torch.from_numpy(y_6_mask),
            "y_bp2": torch.from_numpy(y_bp2_clean),
            "y_bp2_mask": torch.from_numpy(y_bp2_mask),
            "event_y": torch.from_numpy(ev_y),
            "event_mask": torch.from_numpy(ev_m),
            "patient_id": torch.tensor(int(self.rec_pids[rec_i]), dtype=torch.long),
        }


def _ham_v2_antilag_loss(
    out: dict[str, Tensor],
    batch: dict[str, Tensor],
    fredf_w: float = 0.08,
    deriv_w: float = 0.06,
    ps_w: float = 0.05,
    calib_w: float = 0.08,
    antilag_w: float = 0.45,
    timing_w: float = 0.35,
    teacher_out: dict[str, Tensor] | None = None,
    kd_weight: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    """Combined Calibrated Quantile + Anti-Lag Anticipatory Skill + Exact Event-Timing Loss!"""
    y6 = batch["y_6"].float()
    m6 = batch["y_6_mask"].float()
    anc8 = batch["anchors8"].float()
    last_map = out["clean_last_map"].detach().float()
    rec_mean = batch["recent_map_mean"].float()
    q21 = out["q21"].float()
    med = q21[:, :, 10]
    q25 = q21[:, :, 5]
    y_map = y6[:, :, 0]
    m_map = m6[:, :, 0]
    B, H = y_map.shape

    # 1. Core calibrated MAP q21 pinball + shape/calib
    l_map = _pinball_q21(q21, y_map, m_map)
    l_shape = _fredf_deriv_ps_calib_loss(
        q21, y_map, m_map, last_map, out["scale"].float(),
        fredf_w=fredf_w, deriv_w=deriv_w, ps_w=ps_w, calib_w=calib_w,
    )

    # 2. Coherent SBP/DBP + HR + 4 ECG targets
    ybp = batch["y_bp2"].float()
    mbp = batch["y_bp2_mask"].float()
    l_sbp = (F.smooth_l1_loss(out["sbp_med"].float(), ybp[:, :, 0], beta=3.0, reduction="none") * mbp[:, :, 0]).sum() / mbp[:, :, 0].sum().clamp_min(1.0)
    l_dbp = (F.smooth_l1_loss(out["dbp_med"].float(), ybp[:, :, 1], beta=2.0, reduction="none") * mbp[:, :, 1]).sum() / mbp[:, :, 1].sum().clamp_min(1.0)
    l_hr = _pinball_q7(out["hr_q7"], y6[:, :, 1], m6[:, :, 1])
    ecg_terms = []
    for j, denom in enumerate(ECG_LOSS_NORM):
        mj = m6[:, :, 2 + j]
        if mj.sum() > 5.0:
            ecg_terms.append(_pinball_q7(out["ecg_q7"][:, :, j, :] / denom, y6[:, :, 2 + j] / denom, mj))
    l_ecg = (sum(ecg_terms) / len(ecg_terms)) if ecg_terms else torch.zeros((), device=y6.device)

    # 3. 9 Clinical Deterioration Event BCE + New-Onset Pairwise Ranking
    ev_y = batch["event_y"].float()
    ev_m = batch["event_mask"].float()
    l_ev_bce = (F.binary_cross_entropy_with_logits(out["event_logits"].float(), ev_y, reduction="none") * ev_m).sum() / ev_m.sum().clamp_min(1.0)
    l_ev_rank = _ham_pairwise_event_rank_loss(out["event_logits"], ev_y, ev_m, last_map, anc8[:, 1])

    # 4. ZERO-LAG ANTI-MEAN-REVERSION & TRANSITION-WEIGHTED MULTI-HORIZON LOSS (`L_antilag`)
    #    (a) Transition-weighted change Huber across 6 key horizons (3x weight on real moves |dy| >= 8 mmHg!)
    #    (b) Anti-Mean-Reversion residual cosine + Huber loss (destroys lazy right-shifted echoes!)
    #    (c) Multi-scale trajectory slope alignment (5m & 15m velocity matching!)
    h_fracs = (0.05, 0.15, 0.30, 0.50, 0.75, 1.0)
    h_idxs = sorted({min(H - 1, max(0, int(round(f * H)) - 1)) for f in h_fracs})
    mr_x = (last_map - rec_mean).clamp(-40.0, 40.0)
    l_delta_acc = torch.zeros((), device=y6.device)
    l_antic_acc = torch.zeros((), device=y6.device)
    n_h_valid = 0
    for hi in h_idxs:
        ok = m_map[:, hi] > 0.5
        if ok.sum() < 4:
            continue
        dy_t = (y_map[ok, hi] - last_map[ok]).clamp(-80.0, 80.0)
        dy_p = (med[ok, hi] - last_map[ok]).clamp(-80.0, 80.0)
        # 3x upweight on genuine clinical moves >= 8 mmHg
        w_tr = 1.0 + 2.0 * (torch.abs(dy_t) >= 8.0).float()
        l_delta_acc = l_delta_acc + (F.smooth_l1_loss(dy_p, dy_t, beta=2.5, reduction="none") * w_tr).mean() / 10.0

        # Within-batch closed-form linear mean-reversion baseline (strictly detached!)
        if ok.sum() >= 6:
            mx = mr_x[ok]
            mx_c = mx - mx.mean()
            dy_tc = dy_t - dy_t.mean()
            slope_mr = ((mx_c * dy_tc).sum() / (mx_c * mx_c).sum().clamp_min(1.0)).detach()
            dy_mr = (dy_t.mean() + slope_mr * mx_c).detach()
            res_t = dy_t - dy_mr
            res_p = dy_p - dy_mr
            res_tc = res_t - res_t.mean()
            res_pc = res_p - res_p.mean()
            cos = (res_tc * res_pc).sum() / (torch.sqrt((res_tc * res_tc).sum().clamp_min(1e-3) * (res_pc * res_pc).sum().clamp_min(1e-3)) + 1e-4)
            l_antic_acc = l_antic_acc + (1.0 - cos) + 0.15 * F.smooth_l1_loss(res_p, res_t, beta=3.0) / 8.0
        n_h_valid += 1
    l_delta = l_delta_acc / max(n_h_valid, 1)
    l_antic = l_antic_acc / max(n_h_valid, 1)

    # Multi-scale forward trajectory slope alignment (stride ~ 15% and 35% of horizon)
    l_slope = torch.zeros((), device=y6.device)
    n_sl = 0
    for ws in sorted({max(2, H // 6), max(4, H // 3)}):
        if ws >= H:
            continue
        ok_s = (m_map[:, ws:] > 0.5) & (m_map[:, :-ws] > 0.5)
        if ok_s.sum() < 8:
            continue
        st = (y_map[:, ws:] - y_map[:, :-ws])[ok_s]
        sp = (med[:, ws:] - med[:, :-ws])[ok_s]
        w_s = 1.0 + 1.5 * (torch.abs(st) >= 6.0).float()
        l_slope = l_slope + (F.smooth_l1_loss(sp, st, beta=2.5, reduction="none") * w_s).mean() / 10.0
        n_sl += 1
    l_slope = l_slope / max(n_sl, 1)

    # 5. EXACT EVENT-TIMING LOSS ("TO THE T" — `L_timing`):
    #    (a) Minute-by-minute hypo<65 BCE (4x upweighted on new-onset crossings!)
    #    (b) Exact Time-to-Nadir Earth-Mover (CDF L1) + Nadir-Value Huber on active drops!
    #    (c) Alert-Trajectory Consistency (prevents high hypo alert with upward-rebounding downside!)
    step_y = (y_map < 65.0).float()
    is_new_onset = (last_map >= 68.0).float().unsqueeze(1)
    step_w = m_map * (1.0 + 3.0 * is_new_onset * step_y)
    l_step_bce = (F.binary_cross_entropy_with_logits(out["hypo65_step_logits"].float(), step_y, reduction="none") * step_w).sum() / step_w.sum().clamp_min(1.0)

    # Earth-Mover (CDF L1) distance on predicted time-to-nadir distribution for genuine drop episodes
    y_masked_hi = torch.where(m_map > 0.5, y_map, torch.full_like(y_map, 999.0))
    y_nadir_val, y_nadir_idx = y_masked_hi.min(dim=1)  # [B]
    valid_drop = (m_map.sum(dim=1) >= max(4, H // 2)) & (y_nadir_val <= last_map - 6.0)
    if valid_drop.sum() >= 2:
        p_nadir = torch.softmax(out["nadir_logits"].float()[valid_drop], dim=-1)
        cdf_pred = torch.cumsum(p_nadir, dim=-1)
        idx_grid = torch.arange(H, device=y6.device)[None, :]
        cdf_true = (idx_grid >= y_nadir_idx[valid_drop, None]).float()
        l_nadir_emd = torch.abs(cdf_pred - cdf_true).mean() * 4.0  # normalized to ~[0, 2]
        # Supervise predicted depth AT THE TRUE PATIENT NADIR STEP `y_nadir_idx` (zero `amin(dim=1)` loophole!)
        b_vd = torch.where(valid_drop)[0]
        ni_vd = y_nadir_idx[b_vd]
        pred_nadir_med = med[b_vd, ni_vd]
        pred_nadir_q25 = q25[b_vd, ni_vd]
        l_nadir_val = (
            0.5 * F.smooth_l1_loss(pred_nadir_med, y_nadir_val[b_vd], beta=3.0)
            + 0.5 * F.smooth_l1_loss(pred_nadir_q25, y_nadir_val[b_vd], beta=3.0)
        ) / 10.0
    else:
        l_nadir_emd = torch.zeros((), device=y6.device)
        l_nadir_val = torch.zeros((), device=y6.device)

    # Alert-trajectory consistency: penalize q25 staying above 65 mmHg AT THE ACTUAL HYPOTENSIVE STEPS (y_map < 65)!
    # (Eliminates the `q25.amin(dim=1)` reward-hacking shortcut!)
    hypo_steps = (m_map > 0.5) & (y_map < 65.0) & (last_map >= 68.0).unsqueeze(1)
    if bool(hypo_steps.any()):
        l_consist = F.relu(q25[hypo_steps] - 65.0).mean() / 10.0
    else:
        l_consist = torch.zeros((), device=y6.device)

    l_timing = l_step_bce + l_nadir_emd + l_nadir_val + 0.35 * l_consist
    l_antilag = l_delta + 0.55 * l_antic + 0.45 * l_slope

    # 6. PROPER MULTIVARIATE ENERGY SCORE OVER K=8 JOINT TRAJECTORIES (Level + Multi-Scale Velocity!)
    #    Mathematically destroys flat straight lines & forces realistic 12-25 mmHg curved trajectories!
    l_energy = torch.zeros((), device=y6.device)
    if "traj_k8" in out:
        tk = out["traj_k8"].float()  # [B, 8, H]
        K = tk.shape[1]
        sc_e = out["scale"].detach().float().clamp_min(4.0)[:, None, None]
        valid_b = m_map.sum(dim=1) >= max(4, H // 2)
        if valid_b.sum() >= 2:
            mw = m_map[valid_b]  # [Bv, H]
            m_norm = mw.sum(dim=1).clamp_min(1.0)
            yt_n = ((y_map[valid_b] - last_map[valid_b, None]) / sc_e[valid_b, 0]) * mw
            yp_n = ((tk[valid_b] - last_map[valid_b, None, None]) / sc_e[valid_b]) * mw[:, None, :]
            # Level Energy Score: E||X - Y||_2 - 0.5 E||X - X'||_2
            d_xy = torch.sqrt(((yp_n - yt_n[:, None, :]) ** 2).sum(dim=-1) / m_norm[:, None] + 1e-4).mean(dim=1)
            diff_xx = yp_n[:, :, None, :] - yp_n[:, None, :, :]
            d_xx = torch.sqrt((diff_xx * diff_xx).sum(dim=-1) / m_norm[:, None, None] + 1e-4)
            eye = torch.eye(K, device=y6.device, dtype=torch.bool)[None, :, :]
            d_xx_off = d_xx.masked_fill(eye, 0.0).sum(dim=(1, 2)) / float(K * (K - 1))
            es_lvl = (d_xy - 0.5 * d_xx_off).mean()

            # Velocity/Curvature Energy Score on stride w = H // 6 (~5m on 10s, ~10m on 1m)!
            wv = max(2, H // 6)
            mv = mw[:, wv:] * mw[:, :-wv]
            mv_norm = mv.sum(dim=1).clamp_min(1.0)
            vt_n = (yt_n[:, wv:] - yt_n[:, :-wv]) * mv
            vp_n = (yp_n[:, :, wv:] - yp_n[:, :, :-wv]) * mv[:, None, :]
            dv_xy = torch.sqrt(((vp_n - vt_n[:, None, :]) ** 2).sum(dim=-1) / mv_norm[:, None] + 1e-4).mean(dim=1)
            dv_xx = torch.sqrt(((vp_n[:, :, None, :] - vp_n[:, None, :, :]) ** 2).sum(dim=-1) / mv_norm[:, None, None] + 1e-4)
            dv_xx_off = dv_xx.masked_fill(eye, 0.0).sum(dim=(1, 2)) / float(K * (K - 1))
            es_vel = (dv_xy - 0.5 * dv_xx_off).mean()
            l_energy = (es_lvl + 0.8 * es_vel).clamp_min(0.0)

    # 7. Hinged 1-step patch-seam kink guard: ZERO gradient on smooth curved trajectories
    #    (|second-diff| <= 0.40 mmHg), gently irons out only 1-step FM output-patch boundary seams!
    if H >= 3:
        kink_med = torch.abs(med[:, 1:-1] - 0.5 * (med[:, :-2] + med[:, 2:]))
        kink_q25 = torch.abs(q25[:, 1:-1] - 0.5 * (q25[:, :-2] + q25[:, 2:]))
        l_kink = 0.5 * (F.relu(kink_med - 0.40).mean() + F.relu(kink_q25 - 0.40).mean())
    else:
        l_kink = torch.zeros((), device=y6.device)

    total = (
        l_map
        + l_shape
        + 0.08 * l_sbp
        + 0.08 * l_dbp
        + 0.14 * l_hr
        + 0.90 * l_ecg
        + 0.25 * l_ev_bce
        + 0.18 * l_ev_rank
        + float(antilag_w) * l_antilag
        + float(timing_w) * l_timing
        + 0.30 * l_energy
        + 0.08 * l_kink
    )

    kd_val = 0.0
    if teacher_out is not None and kd_weight > 0.0:
        l_kd_map = F.smooth_l1_loss(q21, teacher_out["q21"].detach().float(), beta=2.0) / 4.0
        l_kd_hr = F.smooth_l1_loss(out["hr_q7"].float(), teacher_out["hr_q7"].detach().float(), beta=2.0) / 5.0
        l_kd_step = F.mse_loss(
            torch.sigmoid(out["hypo65_step_logits"].float()),
            torch.sigmoid(teacher_out["hypo65_step_logits"].detach().float()),
        ) * 2.0
        l_kd_nadir = F.kl_div(
            F.log_softmax(out["nadir_logits"].float(), dim=-1),
            F.softmax(teacher_out["nadir_logits"].detach().float(), dim=-1),
            reduction="batchmean",
        )
        l_kd = l_kd_map + 0.20 * l_kd_hr + 0.35 * l_kd_step + 0.35 * l_kd_nadir
        total = total + float(kd_weight) * l_kd
        kd_val = float(l_kd.item())

    return total, {
        "loss": float(total.item()),
        "map": float(l_map.item()),
        "hr": float(l_hr.item()),
        "ecg": float(l_ecg.item()),
        "antilag": float(l_antilag.item()),
        "timing": float(l_timing.item()),
        "kd": kd_val,
    }


@torch.no_grad()
def eval_ham_v2_mode(
    model: nn.Module,
    ds: SwinusHAMv2Dataset,
    device: torch.device,
    batch_size: int = 24,
    corrupt: str = "none",
    cadence_s: int = 10,
) -> dict[str, Any]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    q7_l, sbp_l, dbp_l, hr7_l, ecg7_l, ev_l, stp_l, nad_l, tk_l = [], [], [], [], [], [], [], [], []
    ym_l, mm_l, ybp_l, mbp_l, yhr_l, mhr_l, yecg_l, mecg_l, evy_l, evm_l, anc_l, rmean_l, pid_l = (
        [], [], [], [], [], [], [], [], [], [], [], [], [],
    )
    for b in loader:
        x44 = b["x44"].to(device, non_blocking=True)
        mv = b["mod_vec6"].to(device, non_blocking=True)
        a8 = b["anchors8"].to(device, non_blocking=True)
        mc = b["mode_cuff"].to(device, non_blocking=True)
        dt = b["dt_cuff"].to(device, non_blocking=True)
        if corrupt == "noise":
            x44 = torch.randn_like(x44) * 15.0 + 80.0
            a8 = torch.randn_like(a8) * 15.0 + 80.0
        elif corrupt == "zero":
            x44 = torch.zeros_like(x44)
            a8 = torch.zeros_like(a8)
        elif corrupt == "mismatch":
            x44 = torch.roll(x44, shifts=1, dims=0)
            a8 = torch.roll(a8, shifts=1, dims=0)
            mv = torch.roll(mv, shifts=1, dims=0)
        elif corrupt == "shuffled":
            perm = torch.randperm(x44.shape[-1], device=device)
            x44 = x44[:, :, perm]
        elif corrupt == "prior_only":
            x44 = torch.full_like(x44, float("nan"))
            mv = torch.zeros_like(mv)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x44, mv, a8, mc, dt)
        q7_l.append(out["q7"].float().cpu().numpy())
        sbp_l.append(out["sbp_med"].float().cpu().numpy())
        dbp_l.append(out["dbp_med"].float().cpu().numpy())
        hr7_l.append(out["hr_q7"].float().cpu().numpy())
        ecg7_l.append(out["ecg_q7"].float().cpu().numpy())
        ev_l.append(torch.sigmoid(out["event_logits"].float()).cpu().numpy())
        stp_l.append(torch.sigmoid(out["hypo65_step_logits"].float()).cpu().numpy())
        nad_l.append(out["nadir_logits"].float().cpu().numpy())
        if "traj_k8" in out:
            tk_l.append(out["traj_k8"].float().cpu().numpy())

        ym_l.append(b["y_6"][:, :, 0].numpy())
        mm_l.append(b["y_6_mask"][:, :, 0].numpy())
        ybp_l.append(b["y_bp2"].numpy())
        mbp_l.append(b["y_bp2_mask"].numpy())
        yhr_l.append(b["y_6"][:, :, 1].numpy())
        mhr_l.append(b["y_6_mask"][:, :, 1].numpy())
        yecg_l.append(b["y_6"][:, :, 2:6].numpy())
        mecg_l.append(b["y_6_mask"][:, :, 2:6].numpy())
        evy_l.append(b["event_y"].numpy())
        evm_l.append(b["event_mask"].numpy())
        anc_l.append(out["clean_last_map"].float().cpu().numpy())
        rmean_l.append(b["recent_map_mean"].numpy())
        pid_l.append(b["patient_id"].numpy())

    q7 = np.concatenate(q7_l, axis=0)
    ym = np.concatenate(ym_l, axis=0)
    mm = np.concatenate(mm_l, axis=0)
    yhr = np.concatenate(yhr_l, axis=0)
    mhr = np.concatenate(mhr_l, axis=0)
    hr7 = np.concatenate(hr7_l, axis=0)
    ecg7 = np.concatenate(ecg7_l, axis=0)
    yecg = np.concatenate(yecg_l, axis=0)
    mecg = np.concatenate(mecg_l, axis=0)
    evp = np.concatenate(ev_l, axis=0)
    evy = np.concatenate(evy_l, axis=0)
    evm = np.concatenate(evm_l, axis=0)
    nad = np.concatenate(nad_l, axis=0)
    anc_map = np.concatenate(anc_l, axis=0)
    rmean = np.concatenate(rmean_l, axis=0)
    pids = np.concatenate(pid_l, axis=0)

    res = evaluate_predictions_full(
        np.where(mm > 0.5, ym, np.nan),
        q7,
        anc_map,
        evy[:, :6],
        evm[:, :6],
        pids,
        ym.shape[1],
        hypo_probs_override=evp[:, :6],
    )
    # HR & ECG metrics
    res["hr_mae"] = round(float(np.abs(hr7[:, :, 3] - yhr)[mhr > 0.5].mean()), 4) if (mhr > 0.5).any() else float("nan")
    for j, nm in enumerate(("st_mv", "qrs_ms", "rmssd_ms", "ptt_ms")):
        mj = mecg[:, :, j] > 0.5
        res[f"{nm}_mae"] = round(float(np.abs(ecg7[:, :, j, 3] - yecg[:, :, j])[mj].mean()), 4) if mj.any() else float("nan")

    # LIVE ANTI-LAG & EXACT EVENT-TIMING METRICS!
    H = ym.shape[1]
    med = q7[:, :, 3]
    step_min = cadence_s / 60.0
    antic_scores = {}
    dir_scores = {}
    for lbl, frac in [("mid", 0.50), ("full", 1.0)]:
        hi = min(H - 1, max(0, int(round(frac * H)) - 1))
        ok = (mm[:, hi] > 0.5) & np.isfinite(anc_map) & np.isfinite(rmean)
        if ok.sum() >= 20:
            dy_t = ym[ok, hi] - anc_map[ok]
            dy_p = med[ok, hi] - anc_map[ok]
            mx = anc_map[ok] - rmean[ok]
            X = np.stack([np.ones_like(mx), mx], axis=1)
            coef, *_ = np.linalg.lstsq(X, dy_t, rcond=None)
            dy_mr = X @ coef
            rt, rp = dy_t - dy_mr, dy_p - dy_mr
            denom = float(np.sqrt(((rt - rt.mean()) ** 2).sum() * ((rp - rp.mean()) ** 2).sum()))
            antic_scores[lbl] = round(float(((rt - rt.mean()) * (rp - rp.mean())).sum() / denom), 4) if denom > 1e-8 else 0.0
            big = np.abs(dy_t) >= 8.0
            dir_scores[lbl] = round(float(np.mean(np.sign(dy_p[big]) == np.sign(dy_t[big]))), 4) if big.sum() >= 10 else 0.0
    res["r_antic_mid"] = antic_scores.get("mid", 0.0)
    res["r_antic_full"] = antic_scores.get("full", 0.0)
    res["dir_acc_ge8_mid"] = dir_scores.get("mid", 0.0)
    res["dir_acc_ge8_full"] = dir_scores.get("full", 0.0)

    # Exact time-to-nadir MAE on genuine drop episodes (MAP_now >= 70 dropping < 65!)
    nad_errs = []
    c65_q25_errs = []
    q25 = q7[:, :, 1]
    for i in range(len(ym)):
        if anc_map[i] < 70.0 or (mm[i] > 0.5).sum() < H // 2:
            continue
        yi = np.where(mm[i] > 0.5, ym[i], np.nan)
        below = np.flatnonzero(np.isfinite(yi) & (yi < 65.0))
        if len(below) < 2:
            continue
        t_true_nad = float(np.nanargmin(yi) + 1) * step_min
        t_pred_nad = float(np.argmax(nad[i]) + 1) * step_min
        nad_errs.append(abs(t_pred_nad - t_true_nad))
        t_true_c65 = float(below[0] + 1) * step_min
        cr = np.flatnonzero(q25[i] < 65.0)
        if len(cr) > 0:
            c65_q25_errs.append(abs(float(cr[0] + 1) * step_min - t_true_c65))
    res["nadir_t_mae_min"] = round(float(np.mean(nad_errs)), 2) if nad_errs else None
    res["cross65_q25_t_mae_min"] = round(float(np.mean(c65_q25_errs)), 2) if c65_q25_errs else None
    res["n_hypo_onset_ep"] = len(nad_errs)
    # Trajectory curvature recovery vs real patient chord deviation (target ~0.6-1.0x vs 0.15x straight line!)
    t_grid = np.linspace(0.0, 1.0, H, dtype=np.float32)[None, :]
    med_chord = med[:, :1] * (1.0 - t_grid) + med[:, -1:] * t_grid
    med_curv = float(np.median(np.max(np.abs(med - med_chord), axis=1)))
    real_curvs = []
    for i in range(0, len(ym), max(1, len(ym) // 500)):
        if (mm[i] > 0.5).mean() > 0.85:
            yi = ym[i]
            ch = yi[0] * (1.0 - t_grid[0]) + yi[-1] * t_grid[0]
            real_curvs.append(float(np.max(np.abs(yi - ch)[mm[i] > 0.5])))
    real_curv = float(np.median(real_curvs)) if real_curvs else 10.0
    res["med_curv_mmhg"] = round(med_curv, 2)
    res["real_curv_mmhg"] = round(real_curv, 2)
    if H >= 3:
        # Detect any fixed-index 1-step horizon sinkhole/spike averaged across val predictions!
        mean_curve = med.mean(axis=0)
        glitch = np.abs(mean_curve[1:-1] - 0.5 * (mean_curve[:-2] + mean_curve[2:]))
        res["max_step_glitch_mmhg"] = round(float(glitch.max()), 3)
        res["max_step_glitch_idx"] = int(np.argmax(glitch) + 1)
    if tk_l:
        tk_all = np.concatenate(tk_l, axis=0)  # [N, 8, H]
        tk_chord = tk_all[:, :, :1] * (1.0 - t_grid[:, None, :]) + tk_all[:, :, -1:] * t_grid[:, None, :]
        tk_curv = float(np.median(np.max(np.abs(tk_all - tk_chord), axis=2)))
        res["traj_k8_curv_mmhg"] = round(tk_curv, 2)
        res["traj_curv_ratio"] = round(tk_curv / max(real_curv, 1.0), 3)
    return res


def build_ham_v2_model(
    arch: str,
    hf_repo: str,
    ctx_len: int,
    hor_len: int,
    d_model: int,
    depth: int,
    n_heads: int,
    patch_len: int,
    drop: float,
    train_last_layers: int,
    dora_rank: int,
    dora_alpha: float,
    dora_scope: str,
    dora_dropout: float,
    device: torch.device,
    smooth_step_pos: bool = True,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    if arch == "ham_v2_timestral":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from timestral import load_model

        base_ts = load_model(hf_repo, device="cpu", dtype=torch.float32, local_files_only=True)
        model = SwinusHAMv2Timestral(backbone=base_ts, hor_len=hor_len, d_refine=d_model, smooth_step_pos=smooth_step_pos).to(device)
        model.backbone.transformer.rope.rebuild_inv_freq()
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        layers = model.backbone.transformer.layers
        n_start = max(0, len(layers) - train_last_layers)
        bb_named = []
        for idx_l in range(n_start, len(layers)):
            for n, p in layers[idx_l].named_parameters():
                p.requires_grad_(True)
                bb_named.append((f"backbone.transformer.layers.{idx_l}.{n}", p))
        for nm in ("out_norm", "norm", "head", "output_head"):
            mod = getattr(model.backbone.transformer, nm, None) or getattr(model.backbone, nm, None)
            if mod is not None:
                for n, p in mod.named_parameters():
                    p.requires_grad_(True)
                    bb_named.append((f"backbone.{nm}.{n}", p))
        if hasattr(model.backbone, "representation") and hasattr(model.backbone.representation, "forecast_query"):
            fq = model.backbone.representation.forecast_query
            if isinstance(fq, nn.Parameter):
                fq.requires_grad_(True)
                bb_named.append(("backbone.representation.forecast_query", fq))
        head_named = [(f"boundary_net.{n}", p) for n, p in model.boundary_net.named_parameters()] + [(f"head.{n}", p) for n, p in model.head.named_parameters()]
        return model, [{"named_params": bb_named, "group_tag": "backbone"}, {"named_params": head_named, "group_tag": "head"}]

    if arch == "ham_v2_chronos3_dora":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from chronos import BaseChronosPipeline

        pipe = BaseChronosPipeline.from_pretrained(hf_repo, device_map="cpu", dtype=torch.float32, local_files_only=True)
        base = pipe.model
        model = SwinusHAMv2Chronos3DoRA(backbone=base, hor_len=hor_len, d_refine=d_model, smooth_step_pos=smooth_step_pos).to(device)
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        blocks = model.backbone.encoder.block
        n_start = max(0, len(blocks) - train_last_layers)
        dora_start = min(2, n_start)
        dora_named = _inject_dora_attn(
            blocks, list(range(dora_start, n_start)), r=dora_rank, alpha=dora_alpha, scope=dora_scope, dropout=dora_dropout
        ) if dora_rank > 0 else []
        bb_named = []
        for idx_b in range(n_start, len(blocks)):
            for n, p in blocks[idx_b].named_parameters():
                p.requires_grad_(True)
                bb_named.append((f"backbone.encoder.block.{idx_b}.{n}", p))
        for nm in ("final_layer_norm", "output_patch_embedding"):
            mod = getattr(model.backbone.encoder, nm, None) or getattr(model.backbone, nm, None)
            if mod is not None:
                for n, p in mod.named_parameters():
                    p.requires_grad_(True)
                    bb_named.append((f"backbone.{nm}.{n}", p))
        head_named = [(f"boundary_net.{n}", p) for n, p in model.boundary_net.named_parameters()] + [(f"head.{n}", p) for n, p in model.head.named_parameters()]
        return model, [
            {"named_params": bb_named, "group_tag": "backbone"},
            {"named_params": dora_named, "group_tag": "dora"},
            {"named_params": head_named, "group_tag": "head"},
        ]

    if arch == "ham_v2_edge":
        model = SwinusHAMv2Edge(
            ctx_len=ctx_len, hor_len=hor_len, patch_len=patch_len,
            d_model=d_model, depth=depth, n_heads=n_heads, drop=drop,
            smooth_step_pos=smooth_step_pos,
        ).to(device)
        return model, [{"named_params": list(model.named_parameters()), "group_tag": "head"}]

    raise ValueError(f"Unknown HAM-v2 arch: {arch}")


def load_ham_v2_checkpoint(ckpt_path: Path, device: torch.device) -> nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if str(ck.get("arch", "")).startswith("ham_v3_"):
        from swinus_rhythms.models.swinus_ham_v3 import load_ham_v3_checkpoint

        return load_ham_v3_checkpoint(ckpt_path, device)
    cfg = ck["config"]
    sd_keys = ck["state_dict"].keys()
    use_smooth = any(k.endswith("hor_dec.step_pos_proj.weight") for k in sd_keys)
    mod, _ = build_ham_v2_model(
        arch=str(ck["arch"]),
        hf_repo=str(cfg.get("hf_repo", "mistralai/Timestral-209M")),
        ctx_len=int(cfg["ctx_len"]),
        hor_len=int(cfg["hor_len"]),
        d_model=int(cfg.get("d_model", 256)),
        depth=int(cfg.get("depth", 5)),
        n_heads=int(cfg.get("n_heads", 8)),
        patch_len=int(cfg.get("patch_len", 12)),
        drop=0.0,
        train_last_layers=int(cfg.get("train_last_layers", 6)),
        dora_rank=int(cfg.get("dora_rank", 16)),
        dora_alpha=float(cfg.get("dora_alpha", 32.0)),
        dora_scope=str(cfg.get("dora_scope", "attn")),
        dora_dropout=0.0,
        device=device,
        smooth_step_pos=use_smooth,
    )
    mod.load_state_dict(ck["state_dict"], strict=False)
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--arch", choices=("ham_v2_timestral", "ham_v2_chronos3_dora", "ham_v2_edge"), required=True)
    ap.add_argument("--hf-repo", type=str, default="mistralai/Timestral-209M")
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--teacher-ctx-len", type=int, default=0, help="Optional longer context length fed to teacher during distillation (0 = same as --ctx-len)")
    ap.add_argument("--kd-weight", type=float, default=0.50)
    ap.add_argument("--cadence-s", type=int, default=10)
    ap.add_argument("--ctx-len", type=int, default=1440)
    ap.add_argument("--origin-ctx-len", type=int, default=360)
    ap.add_argument("--hor-len", type=int, default=180)
    ap.add_argument("--train-stride", type=int, default=12)
    ap.add_argument("--train-max-origins-per-rec", type=int, default=64)
    ap.add_argument("--val-stride", type=int, default=90)
    ap.add_argument("--cuff-interval-steps", type=int, default=90)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--patch-len", type=int, default=12)
    ap.add_argument("--drop", type=float, default=0.08)
    ap.add_argument("--train-last-layers", type=int, default=6)
    ap.add_argument("--dora-rank", type=int, default=16)
    ap.add_argument("--dora-alpha", type=float, default=32.0)
    ap.add_argument("--dora-scope", choices=("attn", "all"), default="attn")
    ap.add_argument("--dora-dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--head-lr", type=float, default=4.0e-4)
    ap.add_argument("--dora-lr", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--anchor-wd", type=float, default=0.20)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="cautious_normuon")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--ema-decay", type=float, default=0.990)
    ap.add_argument("--calib-w", type=float, default=0.08)
    ap.add_argument("--antilag-w", type=float, default=0.45)
    ap.add_argument("--timing-w", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)

    train_ctx_len = max(int(args.ctx_len), int(args.teacher_ctx_len)) if args.teacher_ckpt is not None else int(args.ctx_len)
    ds_tr = SwinusHAMv2Dataset(
        store_dir=args.store_dir, split="train", ctx_len=train_ctx_len,
        origin_ctx_len=(args.origin_ctx_len or args.ctx_len), hor_len=args.hor_len,
        stride=args.train_stride, max_origins_per_rec=args.train_max_origins_per_rec,
        mode="any_subset", cuff_interval_steps=args.cuff_interval_steps, gate=gate, seed=args.seed,
    )
    w_tr = ds_tr.patient_importance_weights()
    sampler = WeightedRandomSampler(torch.from_numpy(w_tr), num_samples=max(len(ds_tr), args.batch_size * 16), replacement=True)
    loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=3, pin_memory=True, drop_last=True)

    model, specs = build_ham_v2_model(
        arch=args.arch, hf_repo=args.hf_repo, ctx_len=args.ctx_len, hor_len=args.hor_len,
        d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, patch_len=args.patch_len,
        drop=args.drop, train_last_layers=args.train_last_layers, dora_rank=args.dora_rank,
        dora_alpha=args.dora_alpha, dora_scope=args.dora_scope, dora_dropout=args.dora_dropout, device=device,
    )
    teacher = load_ham_v2_checkpoint(args.teacher_ckpt, device) if args.teacher_ckpt is not None else None

    lr_map = {"backbone": args.lr, "dora": args.dora_lr, "head": args.head_lr}
    opt_specs = [{"named_params": s["named_params"], "lr": lr_map[s["group_tag"]], "group_tag": s["group_tag"]} for s in specs if s["named_params"]]
    n_tot = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.model_name}] arch={args.arch} total={n_tot/1e6:.2f}M trainable={n_tr/1e6:.2f}M train_orig={len(ds_tr)} antilag_w={args.antilag_w} timing_w={args.timing_w}", flush=True)

    opt = build_optimizer(
        opt_specs, optimizer_name=args.optimizer, weight_decay=args.weight_decay,
        muon_lr_mult=args.muon_lr_mult,
        anchor_wd=(args.anchor_wd if args.arch in ("ham_v2_timestral", "ham_v2_chronos3_dora") else 0.0),
        tag=args.model_name,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    ema_shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad} if args.ema_decay > 0.0 else None

    val_modes = {}
    for m_nm in ("inv_causal", "inv_vitals_only", "cuff_ecg", "bp_no_ecg"):
        val_modes[m_nm] = SwinusHAMv2Dataset(
            store_dir=args.store_dir, split="val", ctx_len=args.ctx_len,
            origin_ctx_len=(args.origin_ctx_len or args.ctx_len), hor_len=args.hor_len,
            stride=args.val_stride, max_origins_per_rec=24, mode=m_nm,
            cuff_interval_steps=args.cuff_interval_steps, gate=gate, seed=args.seed,
        )

    best_score = float("inf")
    best_comp_bp = float("inf")
    best_val_dict: dict[str, Any] = {}
    consec_bad = 0
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    history: list[dict[str, Any]] = []
    it = iter(loader)
    t0 = time.monotonic()

    def _next() -> dict[str, Tensor]:
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(loader)
            return next(it)

    for step in range(1, args.steps + 1):
        warm = min(250, max(40, args.steps // 15))
        sc = float(step) / float(warm) if step <= warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc

        model.train()
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        parts_last: dict[str, float] = {}
        ok_step = True

        for _ in range(args.grad_accum):
            b = {k: v.to(device, non_blocking=True) for k, v in _next().items()}
            t_out = None
            x44_stu = b["x44"][:, :, -args.ctx_len :] if b["x44"].shape[-1] > args.ctx_len else b["x44"]
            dt_cuff_stu = b["dt_cuff"].clamp(max=float(args.ctx_len)) if b["x44"].shape[-1] > args.ctx_len else b["dt_cuff"]
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    t_out = teacher(b["x44"], b["mod_vec6"], b["anchors8"], b["mode_cuff"], b["dt_cuff"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x44_stu, b["mod_vec6"], b["anchors8"], b["mode_cuff"], dt_cuff_stu)
                loss, parts_last = _ham_v2_antilag_loss(
                    out, b, calib_w=args.calib_w, antilag_w=args.antilag_w, timing_w=args.timing_w,
                    teacher_out=t_out, kd_weight=(args.kd_weight if teacher is not None else 0.0),
                )
            if not torch.isfinite(loss):
                ok_step = False
                break
            (loss / float(args.grad_accum)).backward()
            acc_loss += float(loss.item()) / float(args.grad_accum)

        if not ok_step:
            opt.zero_grad(set_to_none=True)
            consec_bad += 1
            print(f"  [{args.model_name}] WARN step={step} non-finite loss skipped (consec={consec_bad})", flush=True)
            if consec_bad >= 30:
                raise RuntimeError(f"[{args.model_name}] Aborting after {consec_bad} non-finite steps")
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.5)
        if not torch.isfinite(grad_norm):
            opt.zero_grad(set_to_none=True)
            consec_bad += 1
            print(f"  [{args.model_name}] WARN step={step} non-finite grad_norm skipped (consec={consec_bad})", flush=True)
            if consec_bad >= 30:
                raise RuntimeError(f"[{args.model_name}] Aborting after {consec_bad} non-finite grad_norms")
            continue
        consec_bad = 0
        opt.step()
        if ema_shadow is not None:
            for n, p in model.named_parameters():
                if n in ema_shadow:
                    ema_shadow[n].mul_(args.ema_decay).add_(p.detach().float(), alpha=1.0 - args.ema_decay)

        if step == 1 or step % 200 == 0 or step == args.steps:
            print(
                f"  [{args.model_name}] step={step}/{args.steps} loss={acc_loss:.4f} map={parts_last.get('map',0):.3f} "
                f"antilag={parts_last.get('antilag',0):.3f} timing={parts_last.get('timing',0):.3f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            with _use_ema_weights(model, ema_shadow):
                ev_res = {
                    nm: eval_ham_v2_mode(model, vds, device, batch_size=max(16, args.batch_size), cadence_s=args.cadence_s)
                    for nm, vds in val_modes.items()
                }
            inv_c = ev_res["inv_causal"]
            inv_v = ev_res["inv_vitals_only"]
            cuff = ev_res["cuff_ecg"]
            noecg = ev_res["bp_no_ecg"]
            comp_bp = 0.60 * float(inv_c["crps"]) + 0.40 * float(cuff["crps"])
            # Selection score rewards BOTH top calibration AND true anticipatory skill (zero-lag!)
            sel_score = comp_bp - 0.15 * float(inv_c["r_antic_mid"]) - 0.15 * float(inv_c["r_antic_full"])
            print(
                f"  [VAL {args.model_name}@{step}] COMP_BP={comp_bp:.4f} | "
                f"INV_CAUSAL(crps={inv_c['crps']:.4f} mae={inv_c['mae']:.3f} cov90={inv_c['cov90']:.3f} "
                f"r_antic={inv_c['r_antic_mid']:.3f}/{inv_c['r_antic_full']:.3f} dir8={inv_c['dir_acc_ge8_mid']:.3f} "
                f"nadT={inv_c['nadir_t_mae_min']}m c65T={inv_c['cross65_q25_t_mae_min']}m curv={inv_c.get('traj_curv_ratio', 0):.2f}x glitch={inv_c.get('max_step_glitch_mmhg', 0):.2f}) | "
                f"VITALS_ONLY(crps={inv_v['crps']:.4f} r_antic={inv_v['r_antic_mid']:.3f}/{inv_v['r_antic_full']:.3f}) | "
                f"CUFF(crps={cuff['crps']:.4f}) | NO_ECG(crps={noecg['crps']:.4f})",
                flush=True,
            )
            history.append({"step": step, "comp_bp": round(comp_bp, 4), "sel_score": round(sel_score, 4), "val": ev_res})
            if sel_score < best_score:
                best_score = sel_score
                best_comp_bp = comp_bp
                best_val_dict = ev_res
                with _use_ema_weights(model, ema_shadow):
                    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "arch": args.arch,
                        "schema": "unified_v4_causal",
                        "step": step,
                        "best_comp_bp": best_comp_bp,
                        "best_sel_score": best_score,
                        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                        "state_dict": sd,
                    },
                    args.out_dir / f"{args.model_name}_best.pt",
                )

    # 5 Signal-Blind Controls on best checkpoint!
    best_ck = torch.load(args.out_dir / f"{args.model_name}_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["state_dict"], strict=False)
    blind = {}
    for ctl in ("noise", "zero", "mismatch", "shuffled", "prior_only"):
        cr = eval_ham_v2_mode(model, val_modes["inv_causal"], device, batch_size=max(16, args.batch_size), corrupt=ctl, cadence_s=args.cadence_s)
        blind[ctl] = round(float(cr["crps"]), 4)
    print(f"[{args.model_name}] BEST VAL + 5 BLIND CONTROLS: {json.dumps(blind)}", flush=True)

    metrics = {
        "model_name": args.model_name,
        "arch": args.arch,
        "schema": "unified_v4_causal",
        "test_locked": True,
        "best_comp_bp": round(best_comp_bp, 4),
        "best_sel_score": round(best_score, 4),
        "config": {k: (str(v).split("/")[-1] if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "best_val": best_val_dict,
        "blind_controls_inv_crps": blind,
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"metrics_{args.model_name}_val.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[{args.model_name}] DONE best_comp_bp={best_comp_bp:.4f} best_sel_score={best_score:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
