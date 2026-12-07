"""`swinus` Tier-2 Champion Single-Model Multi-Horizon BP & HR Forecasters.

Two single-model paradigms (STRICTLY Western, ZERO Chinese weights, ZERO ensembles!):
  1. `swinus-chronos3-{473m,1.5b}-dora` (`--arch chronos3_dora`):
       - Amazon Chronos-3 numerical-only backbone (`HF_HUB_OFFLINE=1`, ZERO Qwen!)
       - Hybrid Full-Depth Attention-Only DoRA (`dora_scope="attn"`, `r=16/32`) on lower blocks
         + full-rank last-K encoder blocks (preserving pretrained priors while
         unlocking cross-variate GroupSelfAttention across ALL depths!)
       - Shift-Invariant `CausalDilatedBoundaryNet` capturing crisp recent boundary velocity/coupling
       - 21-Quantile MAP + Coherent `[log(SBP-MAP), log(MAP-DBP), HR]` Multi-Target Head
       - Differentiable Forward Hypotension (<65 & <60 mmHg) New-Onset Ranking Head
  2. `swinus-hybrid-{35m,90m}` (`--arch swinus_hybrid`):
       - Pure-scratch Western Dual-Input (physical mmHg + local arcsinh) Multimodal Forecaster
       - Interleaved Multi-Scale Dilated Causal Conv + Chunked QK-Norm RoPE Transformer + SwiGLU
       - Lossless 128-step Boundary Conv + Non-Crossing 21-Quantile MAP + Coherent SBP/DBP/HR Head

Shared SOTA Training Recipe:
  - Frontier optimizers: `normuon` / `soap` / `muon` / `cautious_normuon` + `L2-SP (anchor_wd=0.10)`
  - `FreDF` Complex Fourier Trajectory Loss + First-Derivative Velocity Loss + NeurIPS 2025 `PS-Loss`
    + Differentiable In-Model Coverage Calibration (`Cov90 -> 0.90`, `Cov50 -> 0.50`)
  - Multi-Mode (`mixed`: Invasive continuous + Sparse Intermittent NIBP Cuff) + Multi-Scale Context Jitter
    + Sensor Block Dropout -> ONE single `swinus` model generalizing across ICU, OR, ward, and ED!
  - Mandatory 5 Signal-Blind Controls (`noise`, `zero`, `mismatch`, `shuffled`, `prior_only`) on `val`!
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from swinus_rhythms.data.datasets import SwinusForecastDataset
from swinus_rhythms.models.swinus_baselines_zs import Q7_LEVELS, evaluate_predictions_full
from swinus_rhythms.models.swinus_jepa import RMSNorm, SwiGLU, TransformerBlock
from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, build_optimizer
from swinus_rhythms.splits import EvaluationGate


@contextmanager
def _use_ema_weights(model: nn.Module, ema_shadow: dict[str, Tensor] | None):
    """Zero-copy VRAM-efficient context manager swapping ONLY trainable EMA shadow weights for val/save."""
    if not ema_shadow:
        yield
        return
    saved: dict[str, Tensor] = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in ema_shadow:
                saved[name] = p.data.detach().clone()
                p.data.copy_(ema_shadow[name].to(device=p.device, dtype=p.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in saved:
                    p.data.copy_(saved[name])

Q21_EXACT = (
    0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40,
    0.50,
    0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99,
)
Q7_IN_Q21 = (2, 4, 7, 10, 13, 16, 18)  # [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

# Compact high-signal 10 covariate subset from cov_ctx [15, L]:
# 0:SBP, 1:DBP, 2:HR, 3:SpO2, 4:PR, 5:RESP, 9:NIBP_MAP, 12:ABP_dpdt_max, 13:ABP_ppv, 14:PPG_amp
COV_SEL_IDX = (0, 1, 2, 3, 4, 5, 9, 12, 13, 14)


def _pinball_q21(pred_q21: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    q = torch.tensor(Q21_EXACT, device=pred_q21.device, dtype=torch.float32).view(1, 1, -1)
    err = target.float().unsqueeze(-1) - pred_q21.float()
    loss = torch.maximum(q * err, (q - 1.0) * err).mean(dim=-1)
    return (loss * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def _fredf_deriv_ps_calib_loss(
    q21: Tensor,
    y: Tensor,
    ym: Tensor,
    last_map: Tensor,
    scale: Tensor,
    fredf_w: float = 0.08,
    deriv_w: float = 0.06,
    ps_w: float = 0.05,
    calib_w: float = 0.04,
) -> Tensor:
    dev = q21.device
    loss = torch.zeros((), device=dev, dtype=torch.float32)
    sc = scale.float().clamp(min=1.5, max=35.0)
    if sc.ndim == 1:
        sc = sc.unsqueeze(-1)
    q50 = q21[:, :, 10].float()
    yf = y.float()
    ym_f = ym.float()
    q_rel = (q50 - last_map[:, None].float()) / sc
    y_rel = (yf - last_map[:, None].float()) / sc

    if deriv_w > 0.0 and q_rel.shape[1] >= 2:
        dq = q_rel[:, 1:] - q_rel[:, :-1]
        dy = y_rel[:, 1:] - y_rel[:, :-1]
        dm = ym_f[:, 1:] * ym_f[:, :-1]
        if dm.sum() > 10:
            loss = loss + deriv_w * (F.smooth_l1_loss(dq, dy, beta=0.5, reduction="none") * dm).sum() / dm.sum().clamp_min(1.0)

    valid_win = ym_f.mean(dim=1) >= 0.80
    if valid_win.any():
        qv = q_rel[valid_win]
        yv = torch.where(ym_f[valid_win] > 0.5, y_rel[valid_win], qv.detach())
        if fredf_w > 0.0 and qv.shape[1] >= 8:
            diff = torch.fft.rfft(qv, dim=-1, norm="ortho") - torch.fft.rfft(yv, dim=-1, norm="ortho")
            loss = loss + fredf_w * torch.sqrt(diff.real.pow(2) + diff.imag.pow(2) + 1e-6).mean()
        if ps_w > 0.0 and qv.shape[1] >= 12:
            H = qv.shape[1]
            p_sizes = [p for p in (10, 20, 40) if H >= 2 * p] or [max(4, H // 3)]
            terms = []
            for psz in p_sizes:
                st = max(2, psz // 2)
                qp = qv.unfold(1, psz, st)
                yp = yv.unfold(1, psz, st)
                qm, ym_p = qp.mean(dim=-1), yp.mean(dim=-1)
                qd, yd = qp - qm.unsqueeze(-1), yp - ym_p.unsqueeze(-1)
                qs = torch.sqrt(qd.pow(2).mean(dim=-1) + 1e-4)
                ys = torch.sqrt(yd.pow(2).mean(dim=-1) + 1e-4)
                corr = ((qd * yd).mean(dim=-1) / (qs * ys + 1e-3)).clamp(-1.0, 1.0)
                active = (ys > 0.12).float()
                l_corr = ((1.0 - corr) * active).sum() / active.sum().clamp_min(1.0)
                terms.append(F.smooth_l1_loss(qm, ym_p, beta=0.5) + 0.75 * F.smooth_l1_loss(qs, ys, beta=0.5) + 0.35 * l_corr)
            loss = loss + ps_w * (sum(terms) / len(terms))

    if calib_w > 0.0 and ym_f.sum() > 20:
        tau = (0.25 * sc).clamp(min=0.5)
        q05, q25, q75, q95 = q21[:, :, 2].float(), q21[:, :, 7].float(), q21[:, :, 13].float(), q21[:, :, 18].float()
        c90 = torch.sigmoid((q95 - yf) / tau) * torch.sigmoid((yf - q05) / tau)
        c50 = torch.sigmoid((q75 - yf) / tau) * torch.sigmoid((yf - q25) / tau)
        ms = ym_f.sum().clamp_min(1.0)
        loss = loss + calib_w * (((c90 * ym_f).sum() / ms - 0.90).pow(2) + 0.5 * ((c50 * ym_f).sum() / ms - 0.50).pow(2))

    return loss


def _pairwise_onset_rank_loss(logits: Tensor, targets: Tensor, mask: Tensor, last_map: Tensor) -> Tensor:
    """Differentiable pairwise AUROC surrogate emphasizing true new-onset hypotension events."""
    loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    cnt = 0
    for k in range(logits.shape[1]):
        thr = 65.0 if k < 3 else 60.0
        ok = (mask[:, k] > 0.5) & (last_map >= thr + 5.0)
        if ok.sum() < 4:
            continue
        yt = targets[ok, k]
        lg = logits[ok, k].float()
        pos = lg[yt > 0.5]
        neg = lg[yt <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        loss = loss + F.softplus(-diff).mean()
        cnt += 1
    return loss / max(cnt, 1)


def _apply_clinical_augs(map_ctx: Tensor, cov_ctx: Tensor, ctx_jitter: float = 0.25, blk_drop: float = 0.25) -> tuple[Tensor, Tensor]:
    B, L = map_ctx.shape
    if ctx_jitter > 0.0 and L >= 120:
        map_ctx = map_ctx.clone()
        cov_ctx = cov_ctx.clone()
        do_j = torch.rand(B, device=map_ctx.device) < ctx_jitter
        if do_j.any():
            drop_l = torch.randint(max(8, int(0.05 * L)), max(16, int(0.45 * L)), (B,), device=map_ctx.device)
            pos = torch.arange(L, device=map_ctx.device).unsqueeze(0)
            mk = do_j.unsqueeze(1) & (pos < drop_l.unsqueeze(1))
            map_ctx = map_ctx.masked_fill(mk, float("nan"))
            cov_ctx = cov_ctx.masked_fill(mk.unsqueeze(1), float("nan"))
    if blk_drop > 0.0 and cov_ctx.shape[1] > 0 and L >= 60:
        if ctx_jitter <= 0.0:
            cov_ctx = cov_ctx.clone()
        C = cov_ctx.shape[1]
        do_b = torch.rand(B, device=map_ctx.device) < blk_drop
        for bi in do_b.nonzero(as_tuple=False).squeeze(-1).tolist():
            n_ch = 1 if torch.rand(()).item() < 0.65 else min(2, C)
            cids = torch.randperm(C, device=map_ctx.device)[:n_ch]
            bl = int(torch.randint(6, max(7, min(40, L // 4)), ()).item())
            st = int(torch.randint(max(0, L - 180), max(1, L - bl), ()).item())
            cov_ctx[bi, cids, st : st + bl] = float("nan")
    return map_ctx, cov_ctx


class CausalDilatedBoundaryNet(nn.Module):
    """Multi-scale causal dilated 1D ConvNet over the most recent `recent_len` steps of ALL channels."""

    def __init__(self, n_vars: int, recent_len: int = 128, hor_len: int = 180, d_model: int = 256):
        super().__init__()
        self.recent_len = recent_len
        self.hor_len = hor_len
        # Per-channel normalized value + observation mask + first difference = 3 * n_vars + 2 mode/dt channels
        in_c = 3 * n_vars + 2
        self.in_proj = nn.Conv1d(in_c, d_model, kernel_size=1)
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, dilation=d) for d in (1, 2, 4, 8, 16)
        ])
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(5)])
        self.q_delta_head = nn.Linear(d_model, hor_len * 21)
        nn.init.zeros_(self.q_delta_head.weight)
        nn.init.zeros_(self.q_delta_head.bias)

    def forward(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        anchor: Tensor,
        scale_loc: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
    ) -> tuple[Tensor, Tensor]:
        raw = torch.cat([map_ctx.unsqueeze(1), cov_ctx], dim=1)  # [B, V, L]
        B, V, L = raw.shape
        rl = min(self.recent_len, L)
        sub = raw[:, :, -rl:]
        obs = torch.isfinite(sub)
        norm = torch.arcsinh((torch.where(obs, sub, anchor.unsqueeze(-1)) - anchor.unsqueeze(-1)) / scale_loc.unsqueeze(-1))
        norm = torch.where(obs, norm, torch.zeros_like(norm)).clamp(-6.0, 6.0)
        diff = torch.zeros_like(norm)
        diff[:, :, 1:] = torch.where(obs[:, :, 1:] & obs[:, :, :-1], norm[:, :, 1:] - norm[:, :, :-1], torch.zeros_like(norm[:, :, 1:])).clamp(-4.0, 4.0)
        m_ch = mode_cuff[:, None, None].expand(B, 1, rl)
        dt_ch = torch.log1p(dt_cuff.clamp_min(0.0))[:, None, None].expand(B, 1, rl) / 5.0
        x = torch.cat([norm, obs.float(), diff, m_ch, dt_ch], dim=1)  # [B, 3V+2, rl]
        h = self.in_proj(x)
        for conv, norm_l in zip(self.convs, self.norms):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            h_new = F.gelu(conv(F.pad(h, (pad, 0))))
            h = h + norm_l(h_new.transpose(1, 2)).transpose(1, 2)
        h_last = h[:, :, -1]  # [B, D]
        q_delta = self.q_delta_head(h_last).view(B, self.hor_len, 21)
        return h_last, q_delta


class DoRALinear(nn.Module):
    """ICML 2024 Oral Weight-Decomposed Low-Rank Adaptation (`W_eff = m * (W0 + s*B@A) / ||...||`)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float | None = None, dropout: float = 0.05):
        super().__init__()
        self.r = int(r)
        self.scale = float(alpha if (alpha is not None and alpha > 0) else 2 * r) / float(r)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        with torch.no_grad():
            self.magnitude = nn.Parameter(base.weight.detach().float().norm(p=2, dim=1).clone())
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        w_comb = self.base.weight.float() + (self.lora_B @ self.lora_A) * self.scale
        mag = self.magnitude.float().clamp(0.05, 50.0)
        w_eff = (mag.unsqueeze(1) / w_comb.norm(p=2, dim=1, keepdim=True).detach().clamp_min(1e-6)) * w_comb
        b = self.base.bias.to(x.dtype) if self.base.bias is not None else None
        return F.linear(self.drop(x), w_eff.to(x.dtype), b)


def _inject_dora_attn(
    blocks: nn.ModuleList,
    block_indices: list[int],
    r: int,
    alpha: float,
    scope: str = "attn",
    dropout: float = 0.05,
) -> list[tuple[str, nn.Parameter]]:
    """Inject DoRA across lower blocks (`scope="attn"`: Time+Group SelfAttn; `scope="all"`: Attn + FFN)."""
    dora_named: list[tuple[str, nn.Parameter]] = []
    for b_idx in block_indices:
        blk = blocks[b_idx]
        for l_idx in (0, 1):
            if l_idx < len(blk.layer) and hasattr(blk.layer[l_idx], "self_attention"):
                sa = blk.layer[l_idx].self_attention
                for proj in ("q", "k", "v", "o"):
                    if hasattr(sa, proj) and isinstance(getattr(sa, proj), nn.Linear):
                        w = DoRALinear(getattr(sa, proj), r=r, alpha=(alpha if alpha > 0 else None), dropout=dropout)
                        setattr(sa, proj, w)
                        for pn in ("lora_A", "lora_B", "magnitude"):
                            dora_named.append((f"backbone.encoder.block.{b_idx}.layer.{l_idx}.self_attention.{proj}.{pn}", getattr(w, pn)))
        if scope == "all" and len(blk.layer) > 2:
            ff = getattr(blk.layer[2], "mlp", None) or getattr(blk.layer[2], "DenseReluDense", None)
            if ff is not None:
                for proj in ("wi", "wi_0", "wi_1", "wo"):
                    if hasattr(ff, proj) and isinstance(getattr(ff, proj), nn.Linear):
                        w = DoRALinear(getattr(ff, proj), r=r, alpha=(alpha if alpha > 0 else None), dropout=dropout)
                        setattr(ff, proj, w)
                        for pn in ("lora_A", "lora_B", "magnitude"):
                            dora_named.append((f"backbone.encoder.block.{b_idx}.layer.2.ffn.{proj}.{pn}", getattr(w, pn)))
    return dora_named


def _compute_anchor_scale(map_ctx: Tensor, cov_ctx: Tensor, last_map: Tensor, min_scale: float = 2.0) -> tuple[Tensor, Tensor]:
    m_s = map_ctx[:, -min(180, map_ctx.shape[1]):]
    ok = torch.isfinite(m_s)
    d = torch.where(ok, m_s - last_map[:, None], torch.zeros_like(m_s))
    sc_m = torch.sqrt((d ** 2).sum(dim=1, keepdim=True) / ok.float().sum(dim=1, keepdim=True).clamp_min(1.0) + 1e-4).clamp(min=min_scale, max=35.0)
    anc_list = [last_map[:, None]]
    sc_list = [sc_m]
    if cov_ctx is not None and cov_ctx.shape[1] > 0:
        ok_c = torch.isfinite(cov_ctx)
        cc = torch.where(ok_c, cov_ctx, torch.zeros_like(cov_ctx))
        cnt = ok_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        cm = cc.sum(dim=-1, keepdim=True) / cnt
        cv = ((torch.where(ok_c, cov_ctx - cm, torch.zeros_like(cov_ctx))) ** 2).sum(dim=-1, keepdim=True) / cnt
        cs = torch.sqrt(cv + 1e-4).clamp(min=1.0, max=120.0)
        anc_list.append(cm.squeeze(-1))
        sc_list.append(cs.squeeze(-1))
    return torch.cat(anc_list, dim=1), torch.cat(sc_list, dim=1)


def _causal_last_finite(x: Tensor, fallback: Tensor) -> Tensor:
    """Strictly causal last finite entry along dim=-1 (ONNX opset-17 clean, zero loops)."""
    B, L = x.shape
    fin = torch.isfinite(x)
    pos = torch.arange(L, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, L)
    idx = torch.where(fin, pos, torch.zeros_like(pos))
    last_i = idx.amax(dim=-1, keepdim=True)
    val = torch.gather(torch.where(fin, x, torch.zeros_like(x)), 1, last_i).squeeze(-1)
    has = fin.float().sum(dim=-1) > 0.5
    return torch.where(has, val, fallback)


def _causal_vital_anchors(cov_ctx: Tensor | None, last_map: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Extract causal patient anchors `(log_up_base [B,1], log_dn_base [B,1], hr_base [B,1])` from `cov_ctx`.

    `COV_SEL_IDX` places `0:SBP`, `1:DBP`, `2:HR` in the first 3 channels of `cov_ctx`.
    Anchoring coherent `[SBP, DBP, HR]` heads around patient-specific causal last values immediately
    eliminates cold-start ~13 bpm HR errors on fast-converging pretrained foundation models!
    """
    B = last_map.shape[0]
    if cov_ctx is None or cov_ctx.shape[1] < 3:
        return (
            torch.full((B, 1), math.log(35.0), device=last_map.device, dtype=torch.float32),
            torch.full((B, 1), math.log(20.0), device=last_map.device, dtype=torch.float32),
            torch.full((B, 1), 75.0, device=last_map.device, dtype=torch.float32),
        )
    last_sbp = _causal_last_finite(cov_ctx[:, 0, :].float(), last_map.float() + 35.0)
    last_dbp = _causal_last_finite(cov_ctx[:, 1, :].float(), last_map.float() - 20.0)
    last_hr = _causal_last_finite(cov_ctx[:, 2, :].float(), torch.full_like(last_map.float(), 75.0)).clamp(30.0, 220.0)
    up = (last_sbp - last_map.float()).clamp(10.0, 120.0)
    dn = (last_map.float() - last_dbp).clamp(8.0, 80.0)
    return torch.log(up).unsqueeze(-1), torch.log(dn).unsqueeze(-1), last_hr.unsqueeze(-1)


def _causal_ffill_map(map_ctx: Tensor, last_map: Tensor) -> Tensor:
    """Strictly causal step-hold fill for sparse Mode-2 cuff traces so Chronos-3 never sees all-NaN context!"""
    B, L = map_ctx.shape
    fin = torch.isfinite(map_ctx)
    idx = torch.where(fin, torch.arange(L, device=map_ctx.device).unsqueeze(0).expand(B, L), torch.zeros((B, L), device=map_ctx.device, dtype=torch.long))
    idx_ff = torch.cummax(idx, dim=1).values
    gathered = torch.gather(torch.where(fin, map_ctx, torch.zeros_like(map_ctx)), 1, idx_ff)
    has_seen = torch.cummax(fin.to(torch.int8), dim=1).values > 0
    # Before first valid reading, leave NaN UNLESS the entire row has < 2 finite points (then fill with last_map)
    n_fin = fin.sum(dim=1, keepdim=True)
    out = torch.where(has_seen, gathered, torch.full_like(map_ctx, float("nan")))
    sparse_row = n_fin < 2
    if sparse_row.any():
        # Ensure non-zero variance (tiny 0.05 mmHg ramp) so Chronos-3 instance norm never divides by 0!
        ramp = torch.linspace(-0.05, 0.05, L, device=map_ctx.device, dtype=map_ctx.dtype).unsqueeze(0)
        fallback = last_map[:, None] + ramp
        out = torch.where(sparse_row, fallback, out)
    # Also guard constant step-hold (zero variance across entire window) with tiny 0.02 mmHg jitter
    out_fin = torch.isfinite(out)
    cnt = out_fin.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    mu = torch.where(out_fin, out, torch.zeros_like(out)).sum(dim=1, keepdim=True) / cnt
    std = torch.sqrt((torch.where(out_fin, out - mu, torch.zeros_like(out)).pow(2).sum(dim=1, keepdim=True) / cnt) + 1e-8)
    flat_row = std < 0.05
    if flat_row.any():
        ramp = torch.linspace(-0.05, 0.05, L, device=map_ctx.device, dtype=map_ctx.dtype).unsqueeze(0)
        out = torch.where(flat_row & out_fin, out + ramp, out)
    return out


def _cdf_hypo_prior_logits(q21: Tensor, hor_len: int) -> Tensor:
    """Zero-shot-accurate quantile-CDF prior logits for MAP < {65, 60} across {short, mid, full} windows.

    Detached so hypotension BCE/rank losses never distort CRPS quantile calibration; 100% ONNX opset-17 safe.
    """
    h_s, h_m = min(30, hor_len), min(90, hor_len)
    qf = q21.detach().float()
    priors = []
    for thr in (65.0, 60.0):
        p_t = torch.sigmoid((thr - qf) / 1.5).mean(dim=-1)  # [B, H]
        for h_end in (h_s, h_m, hor_len):
            p_w = torch.max(p_t[:, :h_end], dim=1).values.clamp(0.005, 0.995)
            priors.append(torch.log(p_w / (1.0 - p_w)))
    return torch.stack(priors, dim=-1).to(q21.dtype)  # [B, 6]


class SwinusChronos3DoRA(nn.Module):
    """`swinus-chronos3-{473m,1.5b}-dora`: Numerical-Only Amazon Chronos-3 + BoundaryNet + Coherent BP/HR."""

    def __init__(
        self,
        backbone: nn.Module,
        n_vars: int,
        hor_len: int,
        recent_len: int = 128,
        d_refine: int = 256,
        use_cdf_hypo_prior: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_vars = n_vars
        self.hor_len = hor_len
        self.use_cdf_hypo_prior = use_cdf_hypo_prior
        self.out_patch = int(backbone.chronos_config.output_patch_size)
        self.num_output_patches = math.ceil(hor_len / self.out_patch)

        q_src = np.asarray(backbone.chronos_config.quantiles, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.b_delta_scale = nn.Parameter(torch.zeros(1))
        self.step_fuse = nn.Sequential(
            nn.Linear(d_refine + 21 + 4, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.step_fuse[-1].weight)
        nn.init.zeros_(self.step_fuse[-1].bias)

        # Auxiliary coherent co-target head: predicts [log(SBP-MAP), log(MAP-DBP), HR] median trajectory!
        self.aux_target_head = nn.Sequential(
            nn.Linear(d_refine + 21 + 4, d_refine // 2),
            nn.GELU(),
            nn.Linear(d_refine // 2, 3),
        )
        nn.init.zeros_(self.aux_target_head[-1].weight)
        nn.init.zeros_(self.aux_target_head[-1].bias)

        # Forward Hypotension (<65 & <60 mmHg) early-warning head
        self.hypo_head = nn.Sequential(
            nn.Linear(d_refine + 7 * 3 + 5, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 6),
        )
        if use_cdf_hypo_prior:
            nn.init.zeros_(self.hypo_head[-1].weight)
            nn.init.zeros_(self.hypo_head[-1].bias)

    def forward(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        last_map: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, L = map_ctx.shape
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=map_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        # Guarantee Chronos-3 never sees all-NaN or zero-variance target series (cures Mode-2 Cuff NaN blowups!)
        map_for_c3 = torch.where(
            mode_cuff[:, None] > 0.5,
            _causal_ffill_map(map_ctx, last_map),
            _causal_ffill_map(map_ctx, last_map),
        )
        raw = torch.cat([map_for_c3.unsqueeze(1), cov_in], dim=1)  # [B, V, L]
        V = raw.shape[1]
        ctx_flat = raw.reshape(B * V, L)
        gids = torch.arange(B, device=map_ctx.device, dtype=torch.long).repeat_interleave(V)

        out_c3 = self.backbone(context=ctx_flat, group_ids=gids, num_output_patches=self.num_output_patches)
        qp = out_c3.quantile_preds[:, :, : self.hor_len].float().permute(0, 2, 1).view(B, V, self.hor_len, -1)
        c3_map_q21 = qp[:, 0, :, :][:, :, self.idx_q21]  # [B, H, 21]
        c3_map_q21 = torch.nan_to_num(c3_map_q21, nan=0.0, posinf=250.0, neginf=20.0)

        anchor, scale_loc = _compute_anchor_scale(map_ctx, cov_in, last_map)
        scale = scale_loc[:, :1]  # [B, 1]
        b_glob, b_q_delta = self.boundary_net(map_ctx, cov_in, anchor, scale_loc, mode_cuff, dt_cuff)

        base_rel = ((c3_map_q21 - last_map[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=map_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        m_feat = mode_cuff[:, None, None].expand(B, self.hor_len, 1)
        dt_feat = (torch.log1p(dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)

        fuse_in = torch.cat([b_step, base_rel, t_pos, log_sc, m_feat, dt_feat], dim=-1)
        delta_q21 = self.step_fuse(fuse_in) + self.b_delta_scale * b_q_delta
        q21 = last_map[:, None, None] + scale[:, :, None] * (base_rel + delta_q21)
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, list(Q7_IN_Q21)]

        # Coherent SBP, DBP, HR point forecasts anchored to causal last vitals: SBP > MAP > DBP guaranteed!
        aux_raw = self.aux_target_head(fuse_in)  # [B, H, 3]
        log_up_b, log_dn_b, hr_b = _causal_vital_anchors(cov_in, last_map)
        map_med = q21_sorted[:, :, 10]
        sbp_med = map_med + torch.exp((log_up_b + aux_raw[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((log_dn_b + aux_raw[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))
        hr_med = (hr_b + aux_raw[:, :, 2] * 15.0).clamp(25.0, 240.0)

        h_s, h_m = min(30, self.hor_len), min(90, self.hor_len)
        s1 = (q7[:, :h_s, :].amin(dim=1) - 65.0) / 10.0
        s2 = (q7[:, :h_m, :].amin(dim=1) - 65.0) / 10.0
        s3 = (q7.amin(dim=1) - 65.0) / 10.0
        anc_f = torch.stack([
            (last_map - 65.0) / 10.0,
            (last_map - 60.0) / 10.0,
            scale.squeeze(-1) / 10.0,
            (q7[:, :, 3].amin(dim=1) - last_map) / 10.0,
            mode_cuff,
        ], dim=-1)
        hypo_logits = self.hypo_head(torch.cat([b_glob, s1, s2, s3, anc_f], dim=-1))
        if self.use_cdf_hypo_prior:
            hypo_logits = _cdf_hypo_prior_logits(q21_sorted, self.hor_len) + hypo_logits

        return {
            "q21": q21_sorted,
            "q7": q7,
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_med,
            "scale": scale.squeeze(-1),
            "hypo_logits": hypo_logits,
        }


class SwinusTimestral(nn.Module):
    """`swinus-timestral-{28m,123m,209m}`: Western Mistral Timestral (Apache-2.0) + BoundaryNet + Coherent BP/HR.

    Uses Timestral's native multivariate `ROLE_TARGET` (MAP) + `ROLE_PAST_COV` (10 hemodynamic covariates)
    packed attention with built-in causal scaling, fused with our shift-invariant `CausalDilatedBoundaryNet`,
    coherent `[log(SBP-MAP), log(MAP-DBP), HR]` head, and forward hypotension early-warning head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        n_vars: int,
        hor_len: int,
        recent_len: int = 128,
        d_refine: int = 256,
        use_cdf_hypo_prior: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_vars = n_vars
        self.hor_len = hor_len
        self.use_cdf_hypo_prior = use_cdf_hypo_prior
        self.ps = int(backbone.config.patch_size)
        self.horizon_patches = math.ceil(hor_len / self.ps)

        q_src = np.asarray(backbone.config.quantile_knots, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.b_delta_scale = nn.Parameter(torch.zeros(1))
        self.step_fuse = nn.Sequential(
            nn.Linear(d_refine + 21 + 4, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.step_fuse[-1].weight)
        nn.init.zeros_(self.step_fuse[-1].bias)

        self.aux_target_head = nn.Sequential(
            nn.Linear(d_refine + 21 + 4, d_refine // 2),
            nn.GELU(),
            nn.Linear(d_refine // 2, 3),
        )
        nn.init.zeros_(self.aux_target_head[-1].weight)
        nn.init.zeros_(self.aux_target_head[-1].bias)
        self.hypo_head = nn.Sequential(
            nn.Linear(d_refine + 7 * 3 + 5, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 6),
        )
        if use_cdf_hypo_prior:
            nn.init.zeros_(self.hypo_head[-1].weight)
            nn.init.zeros_(self.hypo_head[-1].bias)

    def _assemble_packed(self, map_ctx: Tensor, cov_ctx: Tensor, last_map: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
        from timestral.forecaster import pad_to_patch
        from timestral.model import ROLE_PAST_COV, ROLE_TARGET

        B, L = map_ctx.shape
        dev = map_ctx.device
        map_ff = _causal_ffill_map(map_ctx, last_map)
        map_obs = torch.isfinite(map_ff)
        map_val = torch.where(map_obs, map_ff, last_map[:, None])

        if cov_ctx is not None and cov_ctx.shape[1] > 0:
            cov_obs = torch.isfinite(cov_ctx)
            cov_val = torch.where(cov_obs, cov_ctx, torch.zeros_like(cov_ctx))
            rows = torch.cat([map_val[:, None, :], cov_val], dim=1)  # [B, V, L]
            mask = torch.cat([map_obs[:, None, :], cov_obs], dim=1)
        else:
            rows = map_val[:, None, :]
            mask = map_obs[:, None, :]

        rows, mask = pad_to_patch(rows, mask, self.ps)
        V = rows.shape[1]
        group_ids = torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(V)
        roles = [ROLE_TARGET] + [ROLE_PAST_COV] * (V - 1)
        role_ids = torch.tensor(roles, dtype=torch.long, device=dev).repeat(B)
        return rows.reshape(B * V, -1), mask.reshape(B * V, -1), group_ids, role_ids, V

    def forward(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        last_map: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, L = map_ctx.shape
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=map_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        inputs, obs, group_ids, role_ids, V = self._assemble_packed(map_ctx, cov_in, last_map)
        q_all = self.backbone.predict_block(inputs, obs, group_ids, self.horizon_patches, role_ids=role_ids)
        q_bv = q_all.view(B, V, -1, q_all.shape[-1])[:, :, : self.hor_len, :].float()
        ts_map_q21 = q_bv[:, 0, :, :][:, :, self.idx_q21]
        ts_map_q21 = torch.nan_to_num(ts_map_q21, nan=0.0, posinf=250.0, neginf=20.0)

        anchor, scale_loc = _compute_anchor_scale(map_ctx, cov_in, last_map)
        scale = scale_loc[:, :1]
        b_glob, b_q_delta = self.boundary_net(map_ctx, cov_in, anchor, scale_loc, mode_cuff, dt_cuff)

        base_rel = ((ts_map_q21 - last_map[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=map_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        m_feat = mode_cuff[:, None, None].expand(B, self.hor_len, 1)
        dt_feat = (torch.log1p(dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)

        fuse_in = torch.cat([b_step, base_rel, t_pos, log_sc, m_feat, dt_feat], dim=-1)
        delta_q21 = self.step_fuse(fuse_in) + self.b_delta_scale * b_q_delta
        q21 = last_map[:, None, None] + scale[:, :, None] * (base_rel + delta_q21)
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, list(Q7_IN_Q21)]

        aux_raw = self.aux_target_head(fuse_in)
        log_up_b, log_dn_b, hr_b = _causal_vital_anchors(cov_in, last_map)
        map_med = q21_sorted[:, :, 10]
        sbp_med = map_med + torch.exp((log_up_b + aux_raw[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((log_dn_b + aux_raw[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))
        hr_med = (hr_b + aux_raw[:, :, 2] * 15.0).clamp(25.0, 240.0)

        h_s, h_m = min(30, self.hor_len), min(90, self.hor_len)
        s1 = (q7[:, :h_s, :].amin(dim=1) - 65.0) / 10.0
        s2 = (q7[:, :h_m, :].amin(dim=1) - 65.0) / 10.0
        s3 = (q7.amin(dim=1) - 65.0) / 10.0
        anc_f = torch.stack([
            (last_map - 65.0) / 10.0,
            (last_map - 60.0) / 10.0,
            scale.squeeze(-1) / 10.0,
            (q7[:, :, 3].amin(dim=1) - last_map) / 10.0,
            mode_cuff,
        ], dim=-1)
        hypo_logits = self.hypo_head(torch.cat([b_glob, s1, s2, s3, anc_f], dim=-1))
        if self.use_cdf_hypo_prior:
            hypo_logits = _cdf_hypo_prior_logits(q21_sorted, self.hor_len) + hypo_logits

        return {
            "q21": q21_sorted,
            "q7": q7,
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_med,
            "scale": scale.squeeze(-1),
            "hypo_logits": hypo_logits,
        }


class SwinusTiRex(nn.Module):
    """`swinus-tirex-35m`: Western NX-AI TiRex (12-layer sLSTM xLSTM, Apache-2.0) + BoundaryNet + Coherent BP/HR.

    Our #1 zero-shot sparse cuff-anchored architecture from Wave 1, now fine-tuned end-to-end with
    all 11 hemodynamic covariates via `CausalDilatedBoundaryNet`, 21-quantile interpolation + refinement,
    causal-vital-anchored `[SBP, DBP, HR]`, and forward hypotension early warning!
    """

    def __init__(
        self,
        backbone: nn.Module,
        n_vars: int,
        hor_len: int,
        recent_len: int = 128,
        d_refine: int = 256,
        use_cdf_hypo_prior: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_vars = n_vars
        self.hor_len = hor_len
        self.use_cdf_hypo_prior = use_cdf_hypo_prior
        self.out_patch = int(backbone.config.output_patch_size)
        self.n_patches = math.ceil(hor_len / self.out_patch)

        q9 = np.linspace(0.1, 0.9, 9, dtype=np.float32)
        q21 = np.array(Q21_EXACT, dtype=np.float32)
        W = np.zeros((9, 21), dtype=np.float32)
        for j, q in enumerate(q21):
            if q <= q9[0]:
                sl = (q9[0] - q) / (q9[1] - q9[0]) * 0.825
                W[0, j], W[1, j] = 1.0 + sl, -sl
            elif q >= q9[-1]:
                sl = (q - q9[-1]) / (q9[-1] - q9[-2]) * 0.825
                W[-1, j], W[-2, j] = 1.0 + sl, -sl
            else:
                k = max(0, min(7, int(np.searchsorted(q9, q) - 1)))
                t = (q - q9[k]) / (q9[k + 1] - q9[k])
                W[k, j], W[k + 1, j] = 1.0 - t, t
        self.register_buffer("W_q9_to_q21", torch.from_numpy(W))

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.b_delta_scale = nn.Parameter(torch.zeros(1))
        self.step_fuse = nn.Sequential(
            nn.Linear(d_refine + 21 + 4, d_refine),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.step_fuse[-1].weight)
        nn.init.zeros_(self.step_fuse[-1].bias)

        self.aux_target_head = nn.Sequential(
            nn.Linear(d_refine + 21 + 4, d_refine // 2),
            nn.GELU(),
            nn.Linear(d_refine // 2, 3),
        )
        nn.init.zeros_(self.aux_target_head[-1].weight)
        nn.init.zeros_(self.aux_target_head[-1].bias)

        self.hypo_head = nn.Sequential(
            nn.Linear(d_refine + 7 * 3 + 5, d_refine),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(d_refine, 6),
        )
        if use_cdf_hypo_prior:
            nn.init.zeros_(self.hypo_head[-1].weight)
            nn.init.zeros_(self.hypo_head[-1].bias)

    def forward(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        last_map: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B = map_ctx.shape[0]
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=map_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        map_in = _causal_ffill_map(map_ctx, last_map)
        # Replace any leading NaNs before first reading so TiRex sLSTM backward never hits 0/0!
        map_in = torch.where(torch.isfinite(map_in), map_in, last_map[:, None])
        with torch.amp.autocast("cuda", enabled=False):
            q_raw = self.backbone._forecast_single_step(
                map_in.float(), new_patch_count=self.n_patches, dynamic_padding=True
            )  # [B, 9, n_patches * out_patch]
            trx_q9 = q_raw.transpose(1, 2)[:, : self.hor_len, :].float()
            trx_q9 = torch.nan_to_num(trx_q9, nan=0.0, posinf=250.0, neginf=20.0)
            trx_q9, _ = torch.sort(trx_q9, dim=-1)

        anchor, scale_loc = _compute_anchor_scale(map_ctx, cov_in, last_map)
        scale = scale_loc[:, :1]
        b_glob, b_q_delta = self.boundary_net(map_ctx, cov_in, anchor, scale_loc, mode_cuff, dt_cuff)

        rel_q9 = ((trx_q9 - last_map[:, None, None]) / scale[:, :, None]).clamp(-15.0, 15.0)
        base_rel = torch.matmul(rel_q9, self.W_q9_to_q21)
        t_pos = torch.linspace(0.0, 1.0, self.hor_len, device=map_ctx.device)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(scale)[:, :, None].expand(B, self.hor_len, 1)
        m_feat = mode_cuff[:, None, None].expand(B, self.hor_len, 1)
        dt_feat = (torch.log1p(dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, self.hor_len, 1)
        b_step = b_glob.unsqueeze(1).expand(B, self.hor_len, -1)

        fuse_in = torch.cat([b_step, base_rel, t_pos, log_sc, m_feat, dt_feat], dim=-1)
        delta_q21 = self.step_fuse(fuse_in) + self.b_delta_scale * b_q_delta
        q21 = last_map[:, None, None] + scale[:, :, None] * (base_rel + delta_q21)
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, list(Q7_IN_Q21)]

        aux_raw = self.aux_target_head(fuse_in)
        log_up_b, log_dn_b, hr_b = _causal_vital_anchors(cov_in, last_map)
        map_med = q21_sorted[:, :, 10]
        sbp_med = map_med + torch.exp((log_up_b + aux_raw[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((log_dn_b + aux_raw[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))
        hr_med = (hr_b + aux_raw[:, :, 2] * 15.0).clamp(25.0, 240.0)

        h_s, h_m = min(30, self.hor_len), min(90, self.hor_len)
        s1 = (q7[:, :h_s, :].amin(dim=1) - 65.0) / 10.0
        s2 = (q7[:, :h_m, :].amin(dim=1) - 65.0) / 10.0
        s3 = (q7.amin(dim=1) - 65.0) / 10.0
        anc_f = torch.stack([
            (last_map - 65.0) / 10.0,
            (last_map - 60.0) / 10.0,
            scale.squeeze(-1) / 10.0,
            (q7[:, :, 3].amin(dim=1) - last_map) / 10.0,
            mode_cuff,
        ], dim=-1)
        hypo_logits = self.hypo_head(torch.cat([b_glob, s1, s2, s3, anc_f], dim=-1))
        if self.use_cdf_hypo_prior:
            hypo_logits = _cdf_hypo_prior_logits(q21_sorted, self.hor_len) + hypo_logits

        return {
            "q21": q21_sorted,
            "q7": q7,
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_med,
            "scale": scale.squeeze(-1),
            "hypo_logits": hypo_logits,
        }


def chunkwise_gated_deltanet(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    chunk_size: int = 12,
) -> tuple[Tensor, Tensor]:
    """Exact Chunkwise WY Gated DeltaNet recurrence (Yang et al., ICLR 2025) in fp32 for stability.

    S_t = alpha_t * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T,  o_t = q_t^T S_t.
    """
    N, H, T, Dk = q.shape
    Dv = v.shape[-1]
    C = min(chunk_size, T)
    pad_t = (C - (T % C)) % C
    if pad_t > 0:
        q = F.pad(q, (0, 0, pad_t, 0))
        k = F.pad(k, (0, 0, pad_t, 0))
        v = F.pad(v, (0, 0, pad_t, 0))
        alpha = F.pad(alpha, (pad_t, 0), value=1.0)
        beta = F.pad(beta, (pad_t, 0), value=0.0)
    T_pad = q.shape[2]
    Nc = T_pad // C

    orig_dtype = q.dtype
    q_c = q.float().reshape(N, H, Nc, C, Dk)
    k_c = k.float().reshape(N, H, Nc, C, Dk)
    v_c = v.float().reshape(N, H, Nc, C, Dv)
    log_a = torch.log(alpha.float().clamp(1e-4, 1.0 - 1e-6)).reshape(N, H, Nc, C)
    b_c = beta.float().reshape(N, H, Nc, C)

    G = torch.cumsum(log_a, dim=-1)
    gamma = torch.exp(G)

    idx = torch.arange(C, device=q.device)
    causal_mask = idx[:, None] >= idx[None, :]
    strict_lower = idx[:, None] > idx[None, :]

    diff_G = (G.unsqueeze(-1) - G.unsqueeze(-2)).clamp(-30.0, 0.0)
    Gamma = torch.where(causal_mask, torch.exp(diff_G), torch.zeros_like(diff_G))

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    M = torch.where(strict_lower, b_c.unsqueeze(-1) * Gamma * kk, torch.zeros_like(kk))
    L_mat = torch.eye(C, device=q.device, dtype=torch.float32) + M

    rhs_K = (b_c * gamma).unsqueeze(-1) * k_c
    rhs_V = b_c.unsqueeze(-1) * v_c
    W_wy = torch.linalg.solve_triangular(L_mat, rhs_K, upper=False, unitriangular=True)
    U_wy = torch.linalg.solve_triangular(L_mat, rhs_V, upper=False, unitriangular=True)

    qk_Gamma = torch.matmul(q_c, k_c.transpose(-1, -2)) * Gamma
    q_gamma = q_c * gamma.unsqueeze(-1)
    gamma_end = gamma[..., -1]
    k_end_T = (k_c * Gamma[..., -1, :].unsqueeze(-1)).transpose(-1, -2)

    S = torch.zeros(N, H, Dk, Dv, device=q.device, dtype=torch.float32)
    outs = []
    for c in range(Nc):
        U_c = U_wy[:, :, c] - torch.matmul(W_wy[:, :, c], S)
        O_c = torch.matmul(q_gamma[:, :, c], S) + torch.matmul(qk_Gamma[:, :, c], U_c)
        outs.append(O_c)
        S = gamma_end[:, :, c, None, None] * S + torch.matmul(k_end_T[:, :, c], U_c)

    out = torch.stack(outs, dim=2).reshape(N, H, T_pad, Dv)[:, :, pad_t:, :].to(orig_dtype)
    return out, S.to(orig_dtype)


class GatedDeltaNetLayer(nn.Module):
    """Multi-Head Chunkwise Gated DeltaNet with Causal Depthwise Conv1D + SiLU Output Gating."""

    def __init__(self, d_model: int, n_heads: int = 8, chunk_size: int = 12, conv_k: int = 4, drop: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size
        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.ab_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        nn.init.constant_(self.ab_proj.bias[:n_heads], 2.4)
        nn.init.constant_(self.ab_proj.bias[n_heads:], -1.4)
        self.conv_q = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model)
        self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model)
        self.conv_v = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model)
        self.head_norm = RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        N, T, D = x.shape
        h = self.norm(x)
        q, k, v, g = self.in_proj(h).chunk(4, dim=-1)
        q = F.silu(self.conv_q(q.transpose(1, 2))[..., :T].transpose(1, 2))
        k = F.silu(self.conv_k(k.transpose(1, 2))[..., :T].transpose(1, 2))
        v = F.silu(self.conv_v(v.transpose(1, 2))[..., :T].transpose(1, 2))
        q = F.normalize(q.reshape(N, T, self.n_heads, self.d_head).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.reshape(N, T, self.n_heads, self.d_head).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        v = v.reshape(N, T, self.n_heads, self.d_head).transpose(1, 2)
        alpha_raw, beta_raw = self.ab_proj(h).chunk(2, dim=-1)
        alpha = torch.sigmoid(alpha_raw).transpose(1, 2)
        beta = 2.0 * torch.sigmoid(beta_raw).transpose(1, 2)
        o, state = chunkwise_gated_deltanet(q, k, v, alpha, beta, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).reshape(N, T, D) * F.silu(g)
        return x + self.drop(self.out_proj(o)), state


class HemodynamicGatedDeltaBlock(nn.Module):
    """Temporal Exact Chunkwise WY Gated DeltaNet -> (Optional Multi-Scale Conv) -> Cross-Variate Mixing -> SwiGLU."""

    def __init__(self, d_model: int, n_heads: int = 8, chunk_size: int = 12, drop: float = 0.10, use_ms_conv: bool = False):
        super().__init__()
        self.use_ms_conv = use_ms_conv
        if use_ms_conv:
            self.ms_norm = RMSNorm(d_model)
            self.ms_c3 = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model)
            self.ms_c7 = nn.Conv1d(d_model, d_model, kernel_size=7, groups=d_model)
            self.ms_gate = nn.Linear(d_model, d_model, bias=False)
        self.delta_net = GatedDeltaNetLayer(d_model, n_heads=n_heads, chunk_size=chunk_size, drop=drop)
        self.var_norm = RMSNorm(d_model)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.var_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.var_proj = nn.Linear(d_model, d_model, bias=False)
        self.var_drop = nn.Dropout(drop)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mult=2.667, drop=drop)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        B, V, T, D = x.shape
        xf = x.reshape(B * V, T, D)
        if self.use_ms_conv:
            h_c = self.ms_norm(xf).transpose(1, 2)
            c_mix = 0.5 * (self.ms_c3(F.pad(h_c, (2, 0))) + self.ms_c7(F.pad(h_c, (6, 0)))).transpose(1, 2)
            xf = xf + F.silu(self.ms_gate(xf)) * c_mix
        xf, state = self.delta_net(xf)
        x = xf.reshape(B, V, T, D)
        vh = self.var_norm(x).permute(0, 2, 1, 3).reshape(B * T, V, D)
        q, k, v = self.var_qkv(vh).chunk(3, dim=-1)
        q = q.reshape(B * T, V, self.n_heads, self.d_head).transpose(1, 2)
        k = k.reshape(B * T, V, self.n_heads, self.d_head).transpose(1, 2)
        v = v.reshape(B * T, V, self.n_heads, self.d_head).transpose(1, 2)
        vo = F.scaled_dot_product_attention(q, k, v, dropout_p=self.var_drop.p if self.training else 0.0)
        vo = self.var_drop(self.var_proj(vo.transpose(1, 2).reshape(B * T, V, D))).reshape(B, T, V, D).permute(0, 2, 1, 3)
        x = x + vo
        x = x + self.ffn(self.ffn_norm(x))
        state_map = state.reshape(B, V, *state.shape[1:])[:, 0]
        return x, state_map


class SwinusDeltaNetScratch(nn.Module):
    """`swinus-deltanet-{45m,v2-60m}`: Pure-Scratch Linear-Time Exact Chunkwise WY Gated DeltaNet Forecaster.

    Genuinely non-Transformer temporal architecture: maintains associative fast-weight state matrices S_t
    with rank-1 Householder erasure (I - beta_t k_t k_t^T) to rapidly overwrite stale hemodynamic regimes
    after vasopressor boluses, anesthesia induction, arterial flushes, or cuff re-anchoring!
    """

    def __init__(
        self,
        n_vars: int,
        ctx_len: int,
        hor_len: int,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 6,
        patch_len: int = 12,
        chunk_size: int = 12,
        drop: float = 0.12,
        use_ms_conv: bool = False,
        use_cdf_hypo_prior: bool = False,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_len = patch_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_cdf_hypo_prior = use_cdf_hypo_prior

        # Per-variate dual-input patch tokenizer: [x_loc(P), x_phys(P), obs(P), mean, std, slope, mode, dt]
        self.patch_proj = nn.Sequential(
            nn.Linear(3 * patch_len + 5, d_model),
            RMSNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_emb = nn.Parameter(torch.randn(1, n_vars, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            HemodynamicGatedDeltaBlock(d_model, n_heads=n_heads, chunk_size=chunk_size, drop=drop, use_ms_conv=use_ms_conv)
            for _ in range(depth)
        ])
        self.norm = RMSNorm(d_model)
        # Associative fast-weight state readout probe: queries S_final [B, H, dh, dh] directly!
        self.state_q = nn.Parameter(torch.randn(1, n_heads, self.d_head) * 0.02)
        self.state_proj = nn.Linear(d_model, d_model)

        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=min(128, ctx_len), hor_len=hor_len, d_model=d_model)
        self.hor_tokens = nn.Parameter(torch.randn(1, hor_len, d_model) * 0.02)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_out = nn.Linear(d_model, d_model, bias=False)
        self.head_norm = RMSNorm(d_model)
        self.q21_head = nn.Linear(d_model, 21)
        self.aux_head = nn.Linear(d_model, 3)
        nn.init.zeros_(self.aux_head.weight)
        nn.init.zeros_(self.aux_head.bias)
        self.hypo_head = nn.Sequential(
            nn.Linear(3 * d_model + 5, d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, 6),
        )
        if use_cdf_hypo_prior:
            nn.init.zeros_(self.hypo_head[-1].weight)
            nn.init.zeros_(self.hypo_head[-1].bias)

    def forward(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        last_map: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, L = map_ctx.shape
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=map_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        anchor, scale_loc = _compute_anchor_scale(map_ctx, cov_in, last_map)
        scale = scale_loc[:, :1]

        raw = torch.cat([map_ctx.unsqueeze(1), cov_in], dim=1)  # [B, V, L]
        obs = torch.isfinite(raw)
        x_loc = torch.arcsinh((torch.where(obs, raw, anchor.unsqueeze(-1)) - anchor.unsqueeze(-1)) / scale_loc.unsqueeze(-1))
        x_loc = torch.where(obs, x_loc, torch.zeros_like(x_loc)).clamp(-6.0, 6.0)
        x_phys = torch.where(obs, (raw - 80.0) / 30.0, torch.zeros_like(raw)).clamp(-6.0, 6.0)

        P = self.patch_len
        pad_l = (P - (L % P)) % P
        if pad_l > 0:
            x_loc = F.pad(x_loc, (pad_l, 0))
            x_phys = F.pad(x_phys, (pad_l, 0))
            obs_p = F.pad(obs.float(), (pad_l, 0))
        else:
            obs_p = obs.float()

        V = self.n_vars
        T = x_loc.shape[-1] // P
        xl = x_loc.view(B, V, T, P)
        xp = x_phys.view(B, V, T, P)
        op = obs_p.view(B, V, T, P)
        cnt = op.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pm = (xl * op).sum(dim=-1, keepdim=True) / cnt
        ps = torch.sqrt((((xl - pm) ** 2) * op).sum(dim=-1, keepdim=True) / cnt + 1e-4)
        psl = xl[..., -1:] - xl[..., :1]
        mf = mode_cuff[:, None, None, None].expand(B, V, T, 1)
        df = (torch.log1p(dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None, None].expand(B, V, T, 1)

        h = self.patch_proj(torch.cat([xl, xp, op, pm, ps, psl, mf, df], dim=-1)) + self.var_emb[:, :V]
        state_map = None
        for blk in self.blocks:
            h, state_map = blk(h)
        h = self.norm(h)  # [B, V, T, D]
        h_map = h[:, 0, :, :]  # [B, T, D]

        sq = F.normalize(self.state_q.float(), p=2, dim=-1).to(h.dtype)
        s_vec = self.state_proj(torch.einsum("khd,bhde->bkhe", sq, state_map).reshape(B, self.d_model))

        b_glob, b_q_delta = self.boundary_net(map_ctx, cov_in, anchor, scale_loc, mode_cuff, dt_cuff)
        # Memory combines temporal MAP trajectory + latest step of all variates!
        mem = torch.cat([h_map, h[:, :, -1, :]], dim=1)  # [B, T + V, D]
        q = self.cross_q(self.hor_tokens.expand(B, -1, -1) + (b_glob + s_vec).unsqueeze(1))
        kv = self.cross_kv(mem).chunk(2, dim=-1)
        h_dec = F.scaled_dot_product_attention(q, kv[0], kv[1])
        h_dec = self.head_norm(self.cross_out(h_dec) + (b_glob + s_vec).unsqueeze(1))

        rel_q21 = self.q21_head(h_dec) + b_q_delta
        q21 = last_map[:, None, None] + scale[:, :, None] * rel_q21
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, list(Q7_IN_Q21)]

        aux_raw = self.aux_head(h_dec)
        log_up_b, log_dn_b, hr_b = _causal_vital_anchors(cov_in, last_map)
        map_med = q21_sorted[:, :, 10]
        sbp_med = map_med + torch.exp((log_up_b + aux_raw[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((log_dn_b + aux_raw[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))
        hr_med = (hr_b + aux_raw[:, :, 2] * 15.0).clamp(25.0, 240.0)

        anc_f = torch.stack([
            (last_map - 65.0) / 10.0,
            (last_map - 60.0) / 10.0,
            scale.squeeze(-1) / 10.0,
            (q7[:, :, 3].amin(dim=1) - last_map) / 10.0,
            mode_cuff,
        ], dim=-1)
        hypo_logits = self.hypo_head(torch.cat([b_glob, s_vec, h_map[:, -1, :], anc_f], dim=-1))
        if self.use_cdf_hypo_prior:
            hypo_logits = _cdf_hypo_prior_logits(q21_sorted, self.hor_len) + hypo_logits

        return {
            "q21": q21_sorted,
            "q7": q7,
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_med,
            "scale": scale.squeeze(-1),
            "hypo_logits": hypo_logits,
        }


class HybridConvTransformerBlock(nn.Module):
    """Multi-scale causal depthwise Conv1d (local hemodynamic transients) + QK-Norm RoPE Transformer + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, drop: float = 0.08):
        super().__init__()
        self.conv_norm = RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, groups=d_model)
        self.conv_gate = nn.Linear(d_model, d_model, bias=False)
        self.tf_blk = TransformerBlock(d_model, n_heads, drop=drop)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_norm(x).transpose(1, 2)  # [B, D, T]
        c = self.dw_conv(F.pad(h, (4, 0))).transpose(1, 2)  # strictly causal!
        x = x + F.silu(self.conv_gate(x)) * c
        return self.tf_blk(x)


class SwinusHybridScratch(nn.Module):
    """`swinus-hybrid-{35m,55m,90m}`: Pure-Scratch Western Dual-Input Conv + Transformer + Boundary Forecaster."""

    def __init__(
        self,
        n_vars: int,
        ctx_len: int,
        hor_len: int,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 6,
        patch_len: int = 12,
        drop: float = 0.08,
        use_conv_blocks: bool = False,
        use_cdf_hypo_prior: bool = False,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_len = patch_len
        self.use_conv_blocks = use_conv_blocks
        self.use_cdf_hypo_prior = use_cdf_hypo_prior
        # Dual-input patch projection: physical + local-arcsinh + mask per channel
        self.patch_proj = nn.Sequential(
            nn.Linear(3 * n_vars * patch_len + 2, d_model),
            RMSNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        if use_conv_blocks:
            self.blocks = nn.ModuleList([HybridConvTransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        self.norm = RMSNorm(d_model)
        self.boundary_net = CausalDilatedBoundaryNet(n_vars=n_vars, recent_len=min(128, ctx_len), hor_len=hor_len, d_model=d_model)

        # Learned horizon query tokens cross-attending to encoded history + boundary summary
        self.hor_tokens = nn.Parameter(torch.randn(1, hor_len, d_model) * 0.02)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_out = nn.Linear(d_model, d_model, bias=False)
        self.head_norm = RMSNorm(d_model)
        self.q21_head = nn.Linear(d_model, 21)
        self.aux_head = nn.Linear(d_model, 3)
        nn.init.zeros_(self.aux_head.weight)
        nn.init.zeros_(self.aux_head.bias)  # log(SBP-MAP), log(MAP-DBP), HR
        self.hypo_head = nn.Sequential(
            nn.Linear(2 * d_model + 5, d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model, 6),
        )
        if use_cdf_hypo_prior:
            nn.init.zeros_(self.hypo_head[-1].weight)
            nn.init.zeros_(self.hypo_head[-1].bias)

    def forward(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        last_map: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        B, L = map_ctx.shape
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(B, cov_ctx.shape[1], 1, device=map_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)

        anchor, scale_loc = _compute_anchor_scale(map_ctx, cov_in, last_map)
        scale = scale_loc[:, :1]

        raw = torch.cat([map_ctx.unsqueeze(1), cov_in], dim=1)  # [B, V, L]
        obs = torch.isfinite(raw)
        # Dual-input stem: local shift-invariant arcsinh + global physical-scale normalized!
        x_loc = torch.arcsinh((torch.where(obs, raw, anchor.unsqueeze(-1)) - anchor.unsqueeze(-1)) / scale_loc.unsqueeze(-1))
        x_loc = torch.where(obs, x_loc, torch.zeros_like(x_loc)).clamp(-6.0, 6.0)
        x_phys = torch.where(obs, (raw - 80.0) / 30.0, torch.zeros_like(raw)).clamp(-6.0, 6.0)

        P = self.patch_len
        pad_l = (P - (L % P)) % P
        if pad_l > 0:
            x_loc = F.pad(x_loc, (pad_l, 0))
            x_phys = F.pad(x_phys, (pad_l, 0))
            obs_p = F.pad(obs.float(), (pad_l, 0))
        else:
            obs_p = obs.float()
        N = x_loc.shape[-1] // P
        feat = torch.cat([
            x_loc.view(B, self.n_vars, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            x_phys.view(B, self.n_vars, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            obs_p.view(B, self.n_vars, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            mode_cuff[:, None, None].expand(B, N, 1),
            (torch.log1p(dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, N, 1),
        ], dim=-1)

        tok = self.patch_proj(feat)
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)  # [B, N, D]

        b_glob, b_q_delta = self.boundary_net(map_ctx, cov_in, anchor, scale_loc, mode_cuff, dt_cuff)

        # Cross-attend horizon queries to encoded history
        q = self.cross_q(self.hor_tokens.expand(B, -1, -1) + b_glob.unsqueeze(1))
        kv = self.cross_kv(tok).chunk(2, dim=-1)
        h_dec = F.scaled_dot_product_attention(q, kv[0], kv[1])
        h_dec = self.head_norm(self.cross_out(h_dec) + b_glob.unsqueeze(1))

        rel_q21 = self.q21_head(h_dec) + b_q_delta
        q21 = last_map[:, None, None] + scale[:, :, None] * rel_q21
        q21_sorted, _ = torch.sort(q21, dim=-1)
        q7 = q21_sorted[:, :, list(Q7_IN_Q21)]

        aux_raw = self.aux_head(h_dec)
        log_up_b, log_dn_b, hr_b = _causal_vital_anchors(cov_in, last_map)
        map_med = q21_sorted[:, :, 10]
        sbp_med = map_med + torch.exp((log_up_b + aux_raw[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((log_dn_b + aux_raw[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))
        hr_med = (hr_b + aux_raw[:, :, 2] * 15.0).clamp(25.0, 240.0)

        anc_f = torch.stack([
            (last_map - 65.0) / 10.0,
            (last_map - 60.0) / 10.0,
            scale.squeeze(-1) / 10.0,
            (q7[:, :, 3].amin(dim=1) - last_map) / 10.0,
            mode_cuff,
        ], dim=-1)
        hypo_logits = self.hypo_head(torch.cat([b_glob, tok.mean(dim=1), anc_f], dim=-1))
        if self.use_cdf_hypo_prior:
            hypo_logits = _cdf_hypo_prior_logits(q21_sorted, self.hor_len) + hypo_logits

        return {
            "q21": q21_sorted,
            "q7": q7,
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_med,
            "scale": scale.squeeze(-1),
            "hypo_logits": hypo_logits,
        }


@torch.no_grad()
def evaluate_forecaster_on_val(
    model: nn.Module,
    store_dir: Path,
    ctx_len: int,
    hor_len: int,
    stride: int,
    max_origins_per_rec: int,
    cuff_interval_steps: int,
    batch_size: int,
    device: torch.device,
    gate: EvaluationGate,
    run_blind_controls: bool = False,
    origin_ctx_len: int | None = None,
) -> dict[str, Any]:
    model.eval()
    out_modes: dict[str, Any] = {}
    for mode in ("invasive", "cuff_anchored"):
        ds = SwinusForecastDataset(
            store_dir, split="val", ctx_len=ctx_len, hor_len=hor_len,
            stride=stride, max_origins_per_rec=max_origins_per_rec,
            mode=mode, cuff_interval_steps=cuff_interval_steps,
            origin_ctx_len=origin_ctx_len, gate=gate,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

        def _pass(control: str = "real") -> dict[str, Any]:
            q7s, hps, ys, lms, hys, hms, pids = [], [], [], [], [], [], []
            sbp_errs, dbp_errs, hr_errs = [], [], []
            for batch in loader:
                mctx = batch["map_ctx"].to(device, dtype=torch.float32)
                cov = batch["cov_ctx"][:, list(COV_SEL_IDX), :].to(device, dtype=torch.float32)
                lm = batch["last_map"].to(device, dtype=torch.float32)
                mc = batch["mode_cuff"].to(device, dtype=torch.float32)
                dt = batch["dt_cuff"].to(device, dtype=torch.float32)

                if control == "noise":
                    mctx = lm[:, None] + torch.randn_like(mctx) * 15.0
                    cov = torch.randn_like(cov) * 15.0
                elif control == "zero":
                    mctx = torch.zeros_like(mctx)
                    cov = torch.zeros_like(cov)
                elif control == "mismatch":
                    mctx = torch.roll(mctx, shifts=1, dims=0)
                    cov = torch.roll(cov, shifts=1, dims=0)
                elif control == "shuffled":
                    perm = torch.randperm(mctx.shape[1], device=device)
                    mctx = mctx[:, perm]
                    cov = cov[:, :, perm]
                elif control == "prior_only":
                    mctx = torch.full_like(mctx, float("nan"))
                    cov = torch.full_like(cov, float("nan"))

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(mctx, cov, lm, mc, dt, cov_drop_p=0.0)

                q7s.append(out["q7"].float().cpu().numpy())
                hps.append(torch.sigmoid(out["hypo_logits"]).float().cpu().numpy())
                ym = batch["y_mask"].numpy() > 0.5
                ys.append(np.where(ym, batch["y"].numpy(), np.nan))
                lms.append(batch["last_map"].numpy())
                hys.append(batch["hypo_y"].numpy())
                hms.append(batch["hypo_mask"].numpy())
                pids.append(batch["pid"].numpy())

                ya = batch["y_all"].numpy()
                yam = batch["y_all_mask"].numpy() > 0.5
                if np.any(yam[:, :, 1]):
                    sbp_errs.append(np.abs(out["sbp_med"].float().cpu().numpy()[yam[:, :, 1]] - ya[:, :, 1][yam[:, :, 1]]))
                if np.any(yam[:, :, 2]):
                    dbp_errs.append(np.abs(out["dbp_med"].float().cpu().numpy()[yam[:, :, 2]] - ya[:, :, 2][yam[:, :, 2]]))
                if np.any(yam[:, :, 3]):
                    hr_errs.append(np.abs(out["hr_med"].float().cpu().numpy()[yam[:, :, 3]] - ya[:, :, 3][yam[:, :, 3]]))

            res = evaluate_predictions_full(
                np.concatenate(ys), np.concatenate(q7s), np.concatenate(lms),
                np.concatenate(hys), np.concatenate(hms), np.concatenate(pids),
                hor_len, hypo_probs_override=np.concatenate(hps),
            )
            if sbp_errs:
                res["sbp_mae"] = round(float(np.mean(np.concatenate(sbp_errs))), 4)
            if dbp_errs:
                res["dbp_mae"] = round(float(np.mean(np.concatenate(dbp_errs))), 4)
            if hr_errs:
                res["hr_mae"] = round(float(np.mean(np.concatenate(hr_errs))), 4)
            return res

        out_modes[mode] = _pass("real")
        if run_blind_controls and mode == "invasive":
            out_modes["signal_blind_controls"] = {
                c: _pass(c)["mae"] for c in ("noise", "zero", "mismatch", "shuffled", "prior_only")
            }
    return out_modes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--arch", choices=["chronos3_dora", "swinus_hybrid", "swinus_hybrid_v2", "timestral", "tirex", "swinus_deltanet", "swinus_deltanet_v2"], required=True)
    ap.add_argument("--hf-repo", type=str, default="amazon/chronos-3-base")
    ap.add_argument("--third-party-dir", type=str, default=os.environ.get("SWINUS_THIRD_PARTY", "third_party"))
    ap.add_argument("--freeze-output-proj", action="store_true")
    ap.add_argument("--ctx-len", type=int, default=360)
    ap.add_argument("--origin-ctx-len", type=int, default=0)
    ap.add_argument("--hor-len", type=int, default=180)
    ap.add_argument("--train-stride", type=int, default=30)
    ap.add_argument("--train-max-origins-per-rec", type=int, default=32)
    ap.add_argument("--aux-store-dir", type=Path, default=None)
    ap.add_argument("--aux-frac", type=float, default=0.20)
    ap.add_argument("--drop", type=float, default=0.08)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--val-stride", type=int, default=90)
    ap.add_argument("--max-val-origins-per-rec", type=int, default=8)
    ap.add_argument("--cuff-interval-steps", type=int, default=90)
    ap.add_argument("--train-mode", choices=["invasive", "mixed"], default="mixed")
    ap.add_argument("--cuff-prob", type=float, default=0.35)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--patch-len", type=int, default=12)
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--train-last-layers", type=int, default=6)
    ap.add_argument("--dora-rank", type=int, default=16)
    ap.add_argument("--dora-alpha", type=float, default=32.0)
    ap.add_argument("--dora-scope", choices=["attn", "all"], default="attn")
    ap.add_argument("--dora-dropout", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=6e-4)
    ap.add_argument("--dora-lr", type=float, default=3e-4)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="normuon")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--anchor-wd", type=float, default=0.10)
    ap.add_argument("--fredf-w", type=float, default=0.08)
    ap.add_argument("--deriv-w", type=float, default=0.06)
    ap.add_argument("--ps-w", type=float, default=0.05)
    ap.add_argument("--calib-w", type=float, default=0.04)
    ap.add_argument("--cdf-hypo-prior", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)  # HARD LOCK!

    orig_ctx = args.origin_ctx_len if args.origin_ctx_len > 0 else None
    ds_tr = SwinusForecastDataset(
        args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len,
        stride=args.train_stride, max_origins_per_rec=args.train_max_origins_per_rec,
        mode=args.train_mode, cuff_interval_steps=args.cuff_interval_steps,
        cuff_prob_in_mixed=args.cuff_prob, origin_ctx_len=orig_ctx, gate=gate,
    )
    w_tr = ds_tr.patient_importance_weights(patient_alpha=0.5, vol_boost=0.5, hypo_onset_boost=1.5)
    if args.aux_store_dir is not None and args.aux_store_dir.exists() and args.aux_frac > 0.0:
        ds_aux = SwinusForecastDataset(
            args.aux_store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len,
            stride=max(5, args.train_stride // 2), max_origins_per_rec=args.train_max_origins_per_rec,
            mode=args.train_mode, cuff_interval_steps=args.cuff_interval_steps,
            cuff_prob_in_mixed=args.cuff_prob, origin_ctx_len=orig_ctx, gate=gate,
        )
        if len(ds_aux) > 100:
            w_aux = ds_aux.patient_importance_weights(patient_alpha=0.5, vol_boost=0.5, hypo_onset_boost=1.0)
            w_comb = np.concatenate([(1.0 - args.aux_frac) * w_tr, args.aux_frac * w_aux])
            train_ds_all: Any = ConcatDataset([ds_tr, ds_aux])
            print(
                f"[{args.model_name}] Cross-Cadence Mixture ({args.aux_frac:.0%} aux={args.aux_store_dir.name}): "
                f"{len(ds_tr)} primary + {len(ds_aux)} aux = {len(train_ds_all)} origins!",
                flush=True,
            )
        else:
            w_comb, train_ds_all = w_tr, ds_tr
    else:
        w_comb, train_ds_all = w_tr, ds_tr
    sampler = WeightedRandomSampler(torch.from_numpy(w_comb), num_samples=max(len(train_ds_all), args.batch_size * 8), replacement=True)
    loader = DataLoader(train_ds_all, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)

    n_vars = 1 + len(COV_SEL_IDX)
    opt_groups: list[dict[str, Any]] = []

    if args.arch == "chronos3_dora":
        from chronos import Chronos3Pipeline

        pipe = Chronos3Pipeline.from_pretrained(args.hf_repo, local_files_only=True)
        model: nn.Module = SwinusChronos3DoRA(
            backbone=pipe.model, n_vars=n_vars, hor_len=args.hor_len, use_cdf_hypo_prior=args.cdf_hypo_prior
        ).to(device)
        blocks = model.backbone.encoder.block
        n_tot = len(blocks)
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        dora_named: list[tuple[str, nn.Parameter]] = []
        if args.dora_rank > 0:
            n_dora_end = max(0, n_tot - args.train_last_layers)
            dora_named = _inject_dora_attn(
                blocks, list(range(n_dora_end)), r=args.dora_rank, alpha=args.dora_alpha,
                scope=args.dora_scope, dropout=args.dora_dropout,
            )
        bb_named: list[tuple[str, nn.Parameter]] = []
        if args.train_last_layers > 0:
            for bi, blk in enumerate(blocks[-args.train_last_layers :]):
                for pn, p in blk.named_parameters():
                    p.requires_grad_(True)
                    bb_named.append((f"backbone.encoder.block.{n_tot - args.train_last_layers + bi}.{pn}", p))
        out_attrs = ("final_layer_norm",) if args.freeze_output_proj else ("final_layer_norm", "output_patch_embedding")
        for attr in out_attrs:
            sub = getattr(model.backbone.encoder, attr, None) or getattr(model.backbone, attr, None)
            if sub is not None:
                for pn, p in sub.named_parameters():
                    p.requires_grad_(True)
                    bb_named.append((f"backbone.{attr}.{pn}", p))
        head_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")]
        if bb_named:
            opt_groups.append({"named_params": bb_named, "lr": args.lr, "group_tag": "bb"})
        if dora_named:
            opt_groups.append({"named_params": dora_named, "lr": args.dora_lr, "group_tag": "dora"})
        opt_groups.append({"named_params": head_named, "lr": args.head_lr, "group_tag": "head"})
        save_keys = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    elif args.arch == "timestral":
        from timestral import load_model

        base_ts = load_model(args.hf_repo, device="cpu", dtype=torch.float32, local_files_only=True)
        model = SwinusTimestral(
            backbone=base_ts, n_vars=n_vars, hor_len=args.hor_len, use_cdf_hypo_prior=args.cdf_hypo_prior
        ).to(device)
        model.backbone.transformer.rope.rebuild_inv_freq()
        if args.train_last_layers > 0:
            for p in model.backbone.parameters():
                p.requires_grad_(False)
            for blk in model.backbone.transformer.layers[-args.train_last_layers :]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for attr in ("out_norm",):
                sub = getattr(model.backbone.transformer, attr, None)
                if sub is not None:
                    sub.requires_grad_(True)
            if hasattr(model.backbone, "head"):
                model.backbone.head.requires_grad_(True)
            if hasattr(model.backbone, "representation") and hasattr(model.backbone.representation, "forecast_query"):
                model.backbone.representation.forecast_query.requires_grad_(True)
        else:
            model.requires_grad_(True)
        bb_named = [(n, p) for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
        head_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        if bb_named:
            opt_groups.append({"named_params": bb_named, "lr": args.lr, "group_tag": "bb"})
        opt_groups.append({"named_params": head_named, "lr": args.head_lr, "group_tag": "head"})
        save_keys = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    elif args.arch == "tirex":
        import sys

        tp_src = str(Path(args.third_party_dir) / "tirex" / "src")
        if tp_src not in sys.path:
            sys.path.insert(0, tp_src)
        import tirex  # type: ignore

        base_trx = tirex.load_model(args.hf_repo, backend="torch", device=str(device))
        model = SwinusTiRex(
            backbone=base_trx, n_vars=n_vars, hor_len=args.hor_len, use_cdf_hypo_prior=args.cdf_hypo_prior
        ).to(device)
        if args.train_last_layers > 0 and hasattr(model.backbone, "blocks"):
            for p in model.backbone.parameters():
                p.requires_grad_(False)
            for blk in model.backbone.blocks[-args.train_last_layers :]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for attr in ("out_norm", "output_projection", "head"):
                sub = getattr(model.backbone, attr, None)
                if sub is not None:
                    sub.requires_grad_(True)
        else:
            model.requires_grad_(True)
        bb_named = [(n, p) for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
        head_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        if bb_named:
            opt_groups.append({"named_params": bb_named, "lr": args.lr, "group_tag": "bb"})
        opt_groups.append({"named_params": head_named, "lr": args.head_lr, "group_tag": "head"})
        save_keys = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    elif args.arch in ("swinus_deltanet", "swinus_deltanet_v2"):
        model = SwinusDeltaNetScratch(
            n_vars=n_vars, ctx_len=args.ctx_len, hor_len=args.hor_len,
            d_model=args.d_model, depth=args.depth, n_heads=args.n_heads,
            patch_len=args.patch_len, chunk_size=args.chunk_size, drop=args.drop,
            use_ms_conv=(args.arch == "swinus_deltanet_v2"),
            use_cdf_hypo_prior=args.cdf_hypo_prior,
        ).to(device)
        opt_groups.append({"named_params": list(model.named_parameters()), "lr": args.head_lr, "group_tag": "all"})
        save_keys = set(model.state_dict().keys())
    else:
        model = SwinusHybridScratch(
            n_vars=n_vars, ctx_len=args.ctx_len, hor_len=args.hor_len,
            d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, patch_len=args.patch_len,
            drop=args.drop, use_conv_blocks=(args.arch == "swinus_hybrid_v2"),
            use_cdf_hypo_prior=args.cdf_hypo_prior,
        ).to(device)
        opt_groups.append({"named_params": list(model.named_parameters()), "lr": args.head_lr, "group_tag": "all"})
        save_keys = set(model.state_dict().keys())

    n_tot_p = sum(p.numel() for p in model.parameters())
    n_tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[{args.model_name}] arch={args.arch} total_params={n_tot_p/1e6:.2f}M trainable={n_tr_p/1e6:.2f}M "
        f"train_origins={len(ds_tr)} L={args.ctx_len} H={args.hor_len} opt={args.optimizer} ema={args.ema_decay} steps={args.steps}",
        flush=True,
    )

    opt = build_optimizer(
        opt_groups,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        muon_lr_mult=args.muon_lr_mult,
        anchor_wd=args.anchor_wd if args.arch in ("chronos3_dora", "timestral", "tirex") else 0.0,
        tag=args.model_name,
    )
    ema_shadow: dict[str, Tensor] | None = (
        {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        if args.ema_decay > 0.0
        else None
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]

    def _scale_at(step: int) -> float:
        warm = min(300, max(50, args.steps // 10))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = float(step - warm) / float(max(1, args.steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_score = float("inf")
    history: list[dict[str, Any]] = []
    it = iter(loader)
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        sc_lr = _scale_at(step - 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc_lr

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0
        bad_step = False
        for _ in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            mctx = batch["map_ctx"].to(device, non_blocking=True)
            cov = batch["cov_ctx"][:, list(COV_SEL_IDX), :].to(device, non_blocking=True)
            mctx, cov = _apply_clinical_augs(mctx, cov, ctx_jitter=0.25, blk_drop=0.25)
            lm = batch["last_map"].to(device, non_blocking=True)
            mc = batch["mode_cuff"].to(device, non_blocking=True)
            dt = batch["dt_cuff"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            ym = batch["y_mask"].to(device, non_blocking=True)
            y_all = batch["y_all"].to(device, non_blocking=True)
            y_all_m = batch["y_all_mask"].to(device, non_blocking=True)
            hy = batch["hypo_y"].to(device, non_blocking=True)
            hm = batch["hypo_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(mctx, cov, lm, mc, dt, cov_drop_p=0.10)
                l_q21 = _pinball_q21(out["q21"], y, ym)
                l_struct = _fredf_deriv_ps_calib_loss(
                    out["q21"], y, ym, lm, out["scale"],
                    fredf_w=args.fredf_w, deriv_w=args.deriv_w, ps_w=args.ps_w, calib_w=args.calib_w,
                )
                l_sbp = (F.smooth_l1_loss(out["sbp_med"].float(), y_all[:, :, 1].float(), beta=2.0, reduction="none") * y_all_m[:, :, 1]).sum() / y_all_m[:, :, 1].sum().clamp_min(1.0)
                l_dbp = (F.smooth_l1_loss(out["dbp_med"].float(), y_all[:, :, 2].float(), beta=2.0, reduction="none") * y_all_m[:, :, 2]).sum() / y_all_m[:, :, 2].sum().clamp_min(1.0)
                l_hr = (F.smooth_l1_loss(out["hr_med"].float(), y_all[:, :, 3].float(), beta=2.0, reduction="none") * y_all_m[:, :, 3]).sum() / y_all_m[:, :, 3].sum().clamp_min(1.0)
                l_hbce = (F.binary_cross_entropy_with_logits(out["hypo_logits"].float(), hy.float(), reduction="none") * hm).sum() / hm.sum().clamp_min(1.0)
                l_hrank = _pairwise_onset_rank_loss(out["hypo_logits"], hy, hm, lm)
                loss = (l_q21 + l_struct + 0.08 * (l_sbp + l_dbp + l_hr) + 0.25 * l_hbce + 0.15 * l_hrank) / float(args.grad_accum)

            if not torch.isfinite(loss):
                bad_step = True
                break
            loss.backward()
            tot_loss_val += float(loss.item())

        if bad_step:
            opt.zero_grad(set_to_none=True)
            print(f"  [{args.model_name}] WARN step={step} non-finite loss skipped!", flush=True)
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5)
        if not torch.isfinite(grad_norm):
            opt.zero_grad(set_to_none=True)
            print(f"  [{args.model_name}] WARN step={step} non-finite grad_norm skipped!", flush=True)
            continue
        opt.step()
        if ema_shadow is not None:
            dec = min(args.ema_decay, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in ema_shadow:
                        ema_shadow[name].mul_(dec).add_(p.detach().float(), alpha=1.0 - dec)

        if step % 150 == 0 or step == 1:
            print(f"  [{args.model_name}] step={step}/{args.steps} loss={tot_loss_val:.4f} ({time.monotonic() - t0:.1f}s)", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            with _use_ema_weights(model, ema_shadow):
                val_res = evaluate_forecaster_on_val(
                    model, args.store_dir, args.ctx_len, args.hor_len, args.val_stride,
                    args.max_val_origins_per_rec, args.cuff_interval_steps, args.batch_size,
                    device, gate, run_blind_controls=(step == args.steps), origin_ctx_len=orig_ctx,
                )
                inv = val_res["invasive"]
                cuf = val_res["cuff_anchored"]
                # Composite val selection score: 0.6 * invasive CRPS + 0.4 * cuff-anchored CRPS
                comp = 0.60 * float(inv["crps"]) + 0.40 * float(cuf["crps"])
                print(
                    f"  [VAL {args.model_name}@{step}] INV: CRPS={inv['crps']:.4f} MAE={inv['mae']:.3f} Skill={inv['skill_mae_vs_pers']:+.4f} Cov90={inv['cov90']:.3f} | "
                    f"CUFF: CRPS={cuf['crps']:.4f} MAE={cuf['mae']:.3f} Skill={cuf['skill_mae_vs_pers']:+.4f} | COMP={comp:.4f}",
                    flush=True,
                )
                history.append({"step": step, "comp_crps": round(comp, 4), "val": val_res})
                if comp < best_score:
                    best_score = comp
                    sd_save = {k: v.cpu() for k, v in model.state_dict().items() if k in save_keys}
                    torch.save(
                        {
                            "model_name": args.model_name,
                            "arch": args.arch,
                            "step": step,
                            "best_comp_crps": best_score,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "state_dict": sd_save,
                        },
                        args.out_dir / f"{args.model_name}_best.pt",
                    )

    report = {
        "model_name": args.model_name,
        "arch": args.arch,
        "total_params": n_tot_p,
        "trainable_params": n_tr_p,
        "best_val_comp_crps": round(best_score, 4),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"metrics_{args.model_name}_val.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{args.model_name}] DONE best_val_comp_crps={best_score:.4f} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
