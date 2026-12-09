"""`Swinus Rhythms HAM-v3` (`swinus-ham-v3-{209m,1.5b,14m-edge}`):
Zero-Lag Rolling Phase-Aligned & Known-Future Planned-Intervention Multimodal Forecaster.

Built directly on `HAM-v2` (`unified_v4_causal` 44 channels, 100% warm-startable from `HAM-v2`
checkpoints via `--init-from-v2-ckpt`) with two targeted breakthroughs for exact event timing:

  1. **Strictly Clinician-Controllable Known-Future Actuator Stream (`KNOWN_FUTURE_12_IDX`):**
     ONLY clinician-controlled setpoints/pumps/ventilator knobs (12 channels: Propofol rate/Ct,
     Remifentanil rate/Ct, MAC, Inspired volatile agent, Vasopressor, Vasodilator, Rocuronium,
     PEEP, set Tidal Volume, set FiO2) may enter the optional future intervention encoder
     (`HAMv3FutureCtrlNet`). Patient physiological responses (`BIS`, `EXP_AGENT`, `VENT_PIP`,
     `CO`, `SVV`, `PLETH_PERF_INDEX`, `ICP`, `MAP`, `HR`, `SpO2`, `ECG`) are STRICTLY excluded
     from future inputs (zero leakage!).
       - Normalized exclusively with strictly-past `anc44`/`sd44` statistics.
       - Multi-scale causal dilated Conv1d (`d = 1, 3, 9`) over `[fut_norm, fut_delta, fut_obs]`
         learns physiological pharmacodynamic onset curves (vasopressor ~1m, propofol ~3m, volatile ~6m).
       - Zero-initialized residual gate guarantees bit-exact past-only behavior when `fut_ctrl`
         is omitted (`past_only` mode = 40% of training batches), while unlocking true zero-lag
         timing on planned interventions AND interactive "what-if" drug/pressor simulation!
  2. **Paired Multi-Origin Rolling Phase-Alignment & Anti-Echo Loss (`_ham_v3_rolling_phase_loss`):**
     Batches consecutive rolling origin pairs `(t_1, t_2 = t_1 + k)` from the SAME patient stay
     inside one forward pass (zero inference overhead!) and directly aligns predicted rolling
     velocity `y_hat(t_2 + h) - y_hat(t_1 + h)` to true velocity `y(t_2 + h) - y(t_1 + h)` at
     lag 0 while explicitly penalizing stale persistence echoes (`y(t_2) - y(t_1)`) at turning points!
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
from swinus_rhythms.models.swinus_ark_fox import (
    ArkRoutedAttentionBlock,
    ArkRouterLossController,
    FoXMoETransformerBlock,
    FoXPlusEncoder,
    FoXTransformerBlock,
    SparseSwiGLUMoE,
    compute_moe_aux_loss,
)
from swinus_rhythms.models.swinus_baselines_zs import evaluate_predictions_full
from swinus_rhythms.models.swinus_edge import EdgeTransformerBlock
from swinus_rhythms.models.swinus_forecaster import Q21_EXACT, Q7_IN_Q21, _inject_dora_attn, _use_ema_weights
from swinus_rhythms.models.swinus_ham_trend import (
    ALL_BP_COLS,
    ALL_ECG_COLS,
    TGT_HI,
    TGT_LO,
    _fill_variate_for_fm,
    _ham_cdf_event_priors,
    _last_finite_np,
    _safe_nan_to_num,
)
from swinus_rhythms.models.swinus_ham_v2 import (
    CAUSAL_COLS,
    HAM_V2_FM_IDX,
    HAMv2BoundaryNet,
    HAMv2HorizonDecoder,
    N_HAM44_CH,
    N_V2_IN_CH,
    SwinusHAMv2Dataset,
    _HAMv2FMHead,
    _compute_ham44_anchor_scale_and_precursors,
    _ham_v2_antilag_loss,
)
from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, build_optimizer
from swinus_rhythms.splits import EvaluationGate

# STRICTLY clinician-controlled actuators / pump rates / ventilator knobs ONLY (12 channels).
# ZERO patient physiological responses (excludes EXP_AGENT=30, BIS=34/35, PIP=37, CO=40, SVV=41, PI=42, ICP=43)!
KNOWN_FUTURE_12_IDX: tuple[int, ...] = (24, 25, 26, 27, 28, 29, 31, 32, 33, 36, 38, 39)
KNOWN_FUTURE_12_NAMES: tuple[str, ...] = (
    "DRUG_PROPOFOL_RATE",
    "DRUG_PROPOFOL_CT",
    "DRUG_REMI_RATE",
    "DRUG_REMI_CT",
    "ANES_MAC",
    "ANES_INSP_AGENT",
    "DRUG_VASOPRESSOR",
    "DRUG_VASODILATOR",
    "DRUG_ROC_RATE",
    "VENT_PEEP",
    "VENT_TV",
    "VENT_FIO2",
)
N_FUT_CTRL = len(KNOWN_FUTURE_12_IDX)  # 12


def _asinh_smooth(u: Tensor) -> Tensor:
    u_c = u.clamp(-250.0, 250.0)
    au = torch.abs(u_c)
    return (torch.sign(u_c) * torch.log(au + torch.sqrt(au * au + 1.0))).clamp(-6.0, 6.0)


def _extract_last_ctrl12(x44: Tensor, anc44: Tensor) -> Tensor:
    """Strictly past-only last observed actuator value at `<= t` (`[B, 12]`)."""
    idx = list(KNOWN_FUTURE_12_IDX)
    xc = x44[:, idx, :]  # [B, 12, L]
    obs = torch.isfinite(xc)
    L = xc.shape[-1]
    t_idx = torch.arange(L, device=x44.device, dtype=torch.long)[None, None, :]
    last_pos = torch.where(obs, t_idx, torch.zeros_like(t_idx)).amax(dim=-1, keepdim=True)
    last_val = torch.gather(torch.where(obs, xc, torch.zeros_like(xc)), dim=-1, index=last_pos).squeeze(-1)
    has_any = obs.any(dim=-1)
    return torch.where(has_any, last_val, anc44[:, idx])


class HAMv3FutureCtrlNet(nn.Module):
    """Causal Multi-Scale Pharmacodynamic Onset Encoder for Optional Planned Future Actuators.

    100% pure-Rust WASM (`SWH4`) & ONNX opset-17 native (`Conv1d`, `LayerNorm`, `GELU`, `Linear`).
    When `fut_ctrl` is None or all-NaN (`past_only` mode), returns EXACT zeros (`0.0`), preserving
    bit-exact `HAM-v2` behavior and zero-leakage warm-start compatibility!
    """

    def __init__(self, d_model: int = 256, n_ctrl: int = N_FUT_CTRL):
        super().__init__()
        self.d_model = d_model
        self.n_ctrl = n_ctrl
        in_c = 3 * n_ctrl  # [fut_norm(12), fut_delta(12), fut_obs(12)] = 36
        self.in_proj = nn.Conv1d(in_c, d_model, kernel_size=1)
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, dilation=d) for d in (1, 3, 9)
        ])
        self.lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(3)])
        # Zero-init output projection so warm-starting from HAM-v2 starts at exact HAM-v2 performance!
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.delta_map_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.delta_map_head.weight)
        nn.init.zeros_(self.delta_map_head.bias)

    def forward(
        self,
        fut_ctrl: Tensor | None,  # [B, 12, H] raw physical units (NaN where unknown/masked)
        x44: Tensor,              # [B, 44, L] strictly past context
        anc44: Tensor,            # [B, 44] strictly past anchor
        sd44: Tensor,             # [B, 44] strictly past scale
        hor_len: int,
    ) -> tuple[Tensor, Tensor]:
        B = x44.shape[0]
        dev = x44.device
        dtype = anc44.dtype
        if fut_ctrl is None:
            return (
                torch.zeros(B, hor_len, self.d_model, device=dev, dtype=dtype),
                torch.zeros(B, hor_len, device=dev, dtype=dtype),
            )

        idx = list(KNOWN_FUTURE_12_IDX)
        obs = torch.isfinite(fut_ctrl)
        has_fut = (obs.float().sum(dim=(1, 2)) > 0.5).to(dtype)  # [B]
        if not torch.any(has_fut > 0.5):
            return (
                torch.zeros(B, hor_len, self.d_model, device=dev, dtype=dtype),
                torch.zeros(B, hor_len, device=dev, dtype=dtype),
            )

        anc12 = anc44[:, idx].unsqueeze(-1)              # [B, 12, 1]
        sd12 = sd44[:, idx].clamp_min(1e-3).unsqueeze(-1)  # [B, 12, 1]
        last12 = _extract_last_ctrl12(x44, anc44).unsqueeze(-1)  # [B, 12, 1]

        fc_clean = torch.where(obs, fut_ctrl, anc12)
        f_norm = torch.where(obs, _asinh_smooth((fc_clean - anc12) / sd12), torch.zeros_like(fc_clean))
        f_delta = torch.where(obs, _asinh_smooth((fc_clean - last12) / sd12), torch.zeros_like(fc_clean))
        f_obs = obs.float()

        u = torch.cat([f_norm, f_delta, f_obs], dim=1)  # [B, 36, H]
        h = self.in_proj(u)
        for conv, ln in zip(self.convs, self.lns):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            hn = F.gelu(conv(F.pad(h, (pad, 0))))
            h = h + ln(hn.transpose(1, 2)).transpose(1, 2)
        ht = h.transpose(1, 2)  # [B, H, D]
        gate = has_fut[:, None, None]
        fut_feat = self.out_proj(ht) * gate
        fut_map_bias = self.delta_map_head(ht).squeeze(-1) * has_fut[:, None]  # [B, H] in scale units
        return fut_feat, fut_map_bias


class _HAMv3FMHead(_HAMv2FMHead):
    """`HAM-v3` Foundation-Model Refinement Head: 100% weight-compatible with `_HAMv2FMHead` + `fut_ctrl_net`!"""

    def __init__(self, hor_len: int, d_refine: int = 256, n_heads: int = 8, smooth_step_pos: bool = True):
        super().__init__(hor_len=hor_len, d_refine=d_refine, n_heads=n_heads, smooth_step_pos=smooth_step_pos)
        self.fut_ctrl_net = HAMv3FutureCtrlNet(d_model=d_refine, n_ctrl=N_FUT_CTRL)

    def forward(
        self,
        fm_tgt_q21: Tensor,
        b_last: Tensor,
        b_mem: Tensor,
        anchors8: Tensor,
        clean_last_map: Tensor,
        tgt_sc6: Tensor,
        mod_vec6: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        fut_ctrl: Tensor | None = None,
        x44: Tensor | None = None,
        anc44: Tensor | None = None,
        sd44: Tensor | None = None,
    ) -> dict[str, Tensor]:
        B, H = fm_tgt_q21.shape[0], self.hor_len
        dev = fm_tgt_q21.device
        sc_map = tgt_sc6[:, 0:1]

        h_step = self.hor_dec.decode_step_features(b_mem, b_last)  # [B, H, D]
        if fut_ctrl is not None and x44 is not None and anc44 is not None and sd44 is not None:
            fut_feat, fut_map_bias = self.fut_ctrl_net(fut_ctrl, x44, anc44, sd44, H)
            h_step = h_step + fut_feat
        else:
            fut_map_bias = torch.zeros(B, H, device=dev, dtype=h_step.dtype)

        base_map_rel = ((fm_tgt_q21[:, 0] - clean_last_map[:, None, None]) / sc_map[:, :, None]).clamp(-15.0, 15.0)
        t_pos = torch.linspace(0.0, 1.0, H, device=dev)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(sc_map)[:, :, None].expand(B, H, 1)
        m_feat = mode_cuff[:, None, None].expand(B, H, 1)
        dt_feat = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, H, 1)
        mv_step = mod_vec6.unsqueeze(1).expand(B, H, 6)
        meta10 = torch.cat([mv_step, t_pos, log_sc, m_feat, dt_feat], dim=-1)

        map_in = torch.cat([h_step, base_map_rel, meta10], dim=-1)
        delta_map = self.map_fuse(map_in) + 0.15 * self.hor_dec.map_q21_step(h_step) + fut_map_bias.unsqueeze(-1)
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
        tk_raw = self.hor_dec.traj_k8_step(h_step).transpose(1, 2)
        traj_k8 = (map_med[:, None, :] + sc_map[:, :, None] * tk_raw).clamp(TGT_LO[0], TGT_HI[0])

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
        ], dim=-1)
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


class SwinusHAMv3Timestral(nn.Module):
    """`swinus-ham-v3-209m`: Apache-2.0 Timestral-209M + 60-ch BoundaryNet + Known-Future Causal Encoder."""

    def __init__(self, backbone: nn.Module, hor_len: int, recent_len: int = 128, d_refine: int = 256, smooth_step_pos: bool = True):
        super().__init__()
        self.backbone = backbone
        self.hor_len = hor_len
        self.ps = int(backbone.config.patch_size)
        self.horizon_patches = math.ceil(hor_len / self.ps)
        q_src = np.asarray(backbone.config.quantile_knots, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))
        self.boundary_net = HAMv2BoundaryNet(n_ch=N_V2_IN_CH, recent_len=recent_len, d_model=d_refine)
        self.head = _HAMv3FMHead(hor_len=hor_len, d_refine=d_refine, smooth_step_pos=smooth_step_pos)

    def forward(
        self,
        x44: Tensor,
        mod_vec6: Tensor,
        anchors8: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        fut_ctrl: Tensor | None = None,
    ) -> dict[str, Tensor]:
        from timestral.forecaster import pad_to_patch
        from timestral.model import ROLE_PAST_COV, ROLE_TARGET

        B, _, L = x44.shape
        dev = x44.device
        x60, o60, anc44, sd44, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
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
        rows = torch.stack(rows_l, dim=1)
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
        return self.head(
            fm_tgt_q21, b_last, b_mem, anchors8, clean_last_map, tgt_sc6, mod_vec6, mode_cuff, dt_cuff,
            fut_ctrl=fut_ctrl, x44=x44, anc44=anc44, sd44=sd44,
        )


class SwinusHAMv3Chronos3DoRA(nn.Module):
    """`swinus-ham-v3-1.5b`: Chronos-3-Large 1.5B DoRA + Known-Future Causal Actuator Encoder."""

    def __init__(self, backbone: nn.Module, hor_len: int, recent_len: int = 128, d_refine: int = 256, smooth_step_pos: bool = True):
        super().__init__()
        self.backbone = backbone
        self.hor_len = hor_len
        self.out_patch = int(backbone.chronos_config.output_patch_size)
        self.num_output_patches = math.ceil(hor_len / self.out_patch)
        q_src = np.asarray(backbone.chronos_config.quantiles, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))
        self.boundary_net = HAMv2BoundaryNet(n_ch=N_V2_IN_CH, recent_len=recent_len, d_model=d_refine)
        self.head = _HAMv3FMHead(hor_len=hor_len, d_refine=d_refine, smooth_step_pos=smooth_step_pos)

    def forward(
        self,
        x44: Tensor,
        mod_vec6: Tensor,
        anchors8: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        fut_ctrl: Tensor | None = None,
    ) -> dict[str, Tensor]:
        B, _, L = x44.shape
        x60, o60, anc44, sd44, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
        fm_list = []
        for k, ci in enumerate(HAM_V2_FM_IDX):
            if k < 6:
                anc_k = clean_last_map if k == 0 else anchors8[:, k]
                fm_list.append(_fill_variate_for_fm(x44[:, ci, :], anc_k, min_amp=(0.01 if k == 2 else 0.05)))
            else:
                v_cov = x44[:, ci, :]
                fm_list.append(torch.where(torch.isfinite(v_cov), v_cov.clamp(-1000.0, 1000.0), v_cov))
        raw_fm = torch.stack(fm_list, dim=1)
        V = raw_fm.shape[1]
        gids = torch.arange(B, device=x44.device, dtype=torch.long).repeat_interleave(V)
        out_c3 = self.backbone(context=raw_fm.reshape(B * V, L), group_ids=gids, num_output_patches=self.num_output_patches)
        qp = out_c3.quantile_preds[:, :, : self.hor_len].float().permute(0, 2, 1).view(B, V, self.hor_len, -1)
        fm_tgt_q21 = _safe_nan_to_num(qp[:, :6, :, :][:, :, :, self.idx_q21], nan=0.0, posinf=400.0, neginf=-5.0)

        b_last, b_mem = self.boundary_net(x60, o60, mod_vec6, mode_cuff, dt_cuff)
        return self.head(
            fm_tgt_q21, b_last, b_mem, anchors8, clean_last_map, tgt_sc6, mod_vec6, mode_cuff, dt_cuff,
            fut_ctrl=fut_ctrl, x44=x44, anc44=anc44, sd44=sd44,
        )


class SwinusHAMv3Edge(nn.Module):
    """`swinus-ham-v3-edge-14m` (`SWH4`): Zero-Lag Pure-Rust WASM Browser Model with Optional What-If Sliders!"""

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
        edge_mixer: str = "standard",  # standard | fox | fox_plus | fox_plus_loop | ark | ark_mha | fox_moe
        ark_kv_frac: float = 0.15,
        moe_experts: int = 8,
        moe_top_k: int = 2,
        smooth_step_pos: bool = True,
    ):
        super().__init__()
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_len = patch_len
        self.recent_len = min(recent_len, ctx_len)
        self.edge_mixer = str(edge_mixer)

        self.patch_in = nn.Sequential(
            nn.Linear(2 * N_V2_IN_CH * patch_len + 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        n_patches = math.ceil(ctx_len / patch_len)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        if self.edge_mixer == "fox":
            self.blocks = nn.ModuleList([FoXTransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        elif self.edge_mixer == "fox_plus":
            self.blocks = nn.ModuleList([FoXPlusEncoder(d_model, depth=depth, n_heads=n_heads, drop=drop, n_loops=1)])
        elif self.edge_mixer == "fox_plus_loop":
            self.blocks = nn.ModuleList([FoXPlusEncoder(d_model, depth=depth, n_heads=n_heads, drop=drop, n_loops=2)])
        elif self.edge_mixer == "fox_moe":
            self.blocks = nn.ModuleList([
                FoXMoETransformerBlock(d_model, n_heads, n_experts=moe_experts, top_k=moe_top_k, drop=drop)
                for _ in range(depth)
            ])
        elif self.edge_mixer == "ark":
            self.blocks = nn.ModuleList([
                ArkRoutedAttentionBlock(d_model, n_heads, n_kv_heads=max(1, n_heads // 2), target_kv_frac=ark_kv_frac, drop=drop)
                for _ in range(depth)
            ])
        elif self.edge_mixer == "ark_mha":
            self.blocks = nn.ModuleList([
                ArkRoutedAttentionBlock(d_model, n_heads, n_kv_heads=n_heads, target_kv_frac=ark_kv_frac, drop=drop)
                for _ in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([EdgeTransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)
        self.boundary_net = HAMv2BoundaryNet(n_ch=N_V2_IN_CH, recent_len=self.recent_len, d_model=d_model)
        self.glob_fuse = nn.Sequential(
            nn.Linear(2 * d_model + 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.hor_dec = HAMv2HorizonDecoder(
            hor_len=hor_len, d_model=d_model, n_heads=n_heads, n_queries=16, drop=drop,
            smooth_step_pos=smooth_step_pos,
        )
        self.fut_ctrl_net = HAMv3FutureCtrlNet(d_model=d_model, n_ctrl=N_FUT_CTRL)
        self.event_head = nn.Linear(d_model + 16, 9)
        nn.init.zeros_(self.event_head.weight)
        nn.init.zeros_(self.event_head.bias)

        self.register_buffer("lo5_buf", torch.tensor(TGT_LO[1:], dtype=torch.float32).view(1, 1, 5, 1))
        self.register_buffer("hi5_buf", torch.tensor(TGT_HI[1:], dtype=torch.float32).view(1, 1, 5, 1))

    def forward_onnx_tensors(
        self,
        x44: Tensor,
        mod_vec6: Tensor,
        anchors8: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        fut_ctrl: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, _, L = x44.shape
        x60, o60, anc44, sd44, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
        sc_map = tgt_sc6[:, 0:1]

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

        b_last, b_mem = self.boundary_net(x60, o60, mod_vec6, mode_cuff, dt_cuff)
        glob = self.glob_fuse(torch.cat([g_tok, b_last, mod_vec6, mode_cuff[:, None], torch.log(sc_map)], dim=-1))

        mem = torch.cat([tok, b_mem], dim=1)
        hs = self.hor_dec.decode_step_features(mem, glob)
        fut_feat, fut_map_bias = self.fut_ctrl_net(fut_ctrl, x44, anc44, sd44, self.hor_len)
        hs = hs + fut_feat

        rq21 = self.hor_dec.map_q21_step(hs)
        inc21 = torch.cat([rq21[:, :, :1], F.softplus(rq21[:, :, 1:] - 1.5) * 0.25], dim=-1)
        rel21 = torch.matmul(inc21, self.hor_dec.L_cumsum_21)
        rel21 = rel21 - rel21[:, :, 10:11] + rq21[:, :, 10:11] * 0.25 + fut_map_bias.unsqueeze(-1)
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

        p_cdf_step = torch.sigmoid((65.0 - map_q21.detach().float()) / 1.5).mean(dim=-1).clamp(0.005, 0.995)
        cdf_step_logit = torch.log(p_cdf_step / (1.0 - p_cdf_step)).to(hs.dtype)
        hypo65_step_logits = cdf_step_logit + self.hor_dec.hypo65_step_head(hs).squeeze(-1)
        nadir_logits = (-(map_med - clean_last_map[:, None]) / 4.0) + self.hor_dec.nadir_step_head(hs).squeeze(-1)
        tk_raw = self.hor_dec.traj_k8_step(hs).transpose(1, 2)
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

    def forward(
        self,
        x44: Tensor,
        mod_vec6: Tensor,
        anchors8: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        fut_ctrl: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _, _, _, _, tgt_sc6, clean_last_map = _compute_ham44_anchor_scale_and_precursors(x44, anchors8)
        map_q21, sbp_med, dbp_med, hr_q7, ecg_q7, event_logits, hypo65_step_logits, nadir_logits, traj_k8 = self.forward_onnx_tensors(
            x44, mod_vec6, anchors8, mode_cuff, dt_cuff, fut_ctrl=fut_ctrl,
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


class SwinusHAMv3Dataset(SwinusHAMv2Dataset):
    """44-ch causal dataset emitting optional clinician-controlled `fut_ctrl [12, H]` AND paired rolling origins!"""

    def __init__(
        self,
        store_dir: Path,
        split: str,
        ctx_len: int,
        hor_len: int,
        stride: int,
        max_origins_per_rec: int = 24,
        mode: str = "any_subset",  # any_subset | inv_causal | inv_planned | inv_vitals_only | cuff_ecg | bp_no_ecg
        cuff_interval_steps: int = 90,
        origin_ctx_len: int | None = None,
        return_pair: bool = False,
        pair_shifts: tuple[int, ...] = (18, 30, 45),
        past_only_prob: float = 0.65,
        gate: EvaluationGate | None = None,
        seed: int = 2026,
    ):
        super().__init__(
            store_dir=store_dir, split=split, ctx_len=ctx_len, hor_len=hor_len,
            stride=stride, max_origins_per_rec=max_origins_per_rec, mode=mode,
            cuff_interval_steps=cuff_interval_steps, origin_ctx_len=origin_ctx_len,
            gate=gate, seed=seed,
        )
        self.return_pair = bool(return_pair and self.is_train)
        self.pair_shifts = tuple(int(s) for s in pair_shifts)
        self.past_only_prob = float(min(max(past_only_prob, 0.0), 1.0))

    def _build_single_item(
        self,
        rec_i: int,
        rel_t: int,
        idx_seed: int,
        forced_eff_mode: str | None = None,
        forced_fut_policy: str | None = None,
    ) -> dict[str, Tensor]:
        a = int(self.offsets[rec_i])
        start_rel = max(0, rel_t - self.ctx_len)
        seg_raw = np.array(self.series[a + start_rel : a + rel_t], dtype=np.float32)
        fut_raw = np.array(self.series[a + rel_t : a + rel_t + self.hor_len], dtype=np.float32)

        ctx_raw = np.full((self.ctx_len, N_HAM44_CH), np.nan, dtype=np.float32)
        ctx_raw[self.ctx_len - seg_raw.shape[0] :, : self.n_ch_store] = seg_raw
        ctx_raw[:, 3] = np.where(np.isfinite(ctx_raw[:, 3]), ctx_raw[:, 3], ctx_raw[:, 16])
        fut_hr = np.where(np.isfinite(fut_raw[:, 3]), fut_raw[:, 3], fut_raw[:, 16])

        # Extract strictly clinician-controlled future actuator schedule [12, H]
        fut_ctrl = np.full((N_FUT_CTRL, self.hor_len), np.nan, dtype=np.float32)
        if self.n_ch_store >= 44:
            for k, ci in enumerate(KNOWN_FUTURE_12_IDX):
                fut_ctrl[k, : fut_raw.shape[0]] = fut_raw[:, ci]

        has_raw_map = bool(np.isfinite(ctx_raw[:, 0]).sum() >= 3)
        has_raw_ecg = bool(np.isfinite(ctx_raw[:, 16]).sum() >= 3 or np.isfinite(ctx_raw[:, 22]).sum() >= 3)

        if forced_eff_mode is not None:
            eff_mode = forced_eff_mode
        elif self.mode == "any_subset" and self.is_train:
            r = float(np.random.rand())
            if not has_raw_map:
                eff_mode = "ecg_only"
            elif r < 0.42:
                eff_mode = "inv_causal"
            elif r < 0.70:
                eff_mode = "cuff_ecg"
            elif r < 0.80 and has_raw_ecg:
                eff_mode = "ecg_only"
            elif r < 0.93:
                eff_mode = "bp_no_ecg"
            else:
                eff_mode = "minimal_ward"
        else:
            eff_mode = "inv_causal" if self.mode == "any_subset" else self.mode

        dt_cuff = 0.0
        mode_cuff = 0.0
        if eff_mode in ("inv_causal", "inv_planned"):
            ctx_use = ctx_raw.copy()
            anc_map = _last_finite_np(ctx_use[:, 0], 80.0)
        elif eff_mode == "inv_vitals_only":
            ctx_use = ctx_raw.copy()
            ctx_use[:, list(CAUSAL_COLS)] = np.nan
            fut_ctrl[:] = np.nan
            anc_map = _last_finite_np(ctx_use[:, 0], 80.0)
        elif eff_mode == "cuff_ecg":
            ctx_use, anc_map, dt_cuff = self._apply_cuff_mask(ctx_raw, idx_seed)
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
        else:
            ctx_use, anc_map, dt_cuff = self._apply_cuff_mask(ctx_raw, idx_seed)
            if float(np.random.rand()) < 0.45:
                ctx_use[:, list(ALL_BP_COLS)] = np.nan
                anc_map = 80.0
                dt_cuff = float(self.ctx_len)
            if float(np.random.rand()) < 0.50:
                ctx_use[:, list(ALL_ECG_COLS)] = np.nan
            ctx_use[:, list(CAUSAL_COLS)] = np.nan
            fut_ctrl[:] = np.nan
            if not np.isfinite(anc_map):
                anc_map = 80.0
            mode_cuff = 1.0

        # Future actuator masking policy (strictly ZERO in past-only eval modes!)
        if self.is_train:
            pol = forced_fut_policy
            if pol is None:
                rf = float(np.random.rand())
                p_past = self.past_only_prob
                p_full = p_past + 0.58 * (1.0 - p_past)
                pol = "past_only" if rf < p_past else ("planned_full" if rf < p_full else "planned_partial")
            if pol == "past_only":
                fut_ctrl[:] = np.nan
                if float(np.random.rand()) < 0.30:
                    ctx_use[:, list(CAUSAL_COLS)] = np.nan
            elif pol == "planned_partial":
                # Either short planned prefix (first 25-60% of horizon) or random actuator subset (what-if sliders!)
                if float(np.random.rand()) < 0.50:
                    cut = int(np.random.randint(max(2, self.hor_len // 5), max(3, int(self.hor_len * 0.65))))
                    fut_ctrl[:, cut:] = np.nan
                else:
                    for k in range(N_FUT_CTRL):
                        if float(np.random.rand()) < 0.45:
                            fut_ctrl[k, :] = np.nan
        else:
            if eff_mode != "inv_planned":
                fut_ctrl[:] = np.nan

        has_abp = 1.0 if (mode_cuff < 0.5 and np.isfinite(ctx_use[:, 0]).sum() >= 3) else 0.0
        has_cuff = 1.0 if (np.isfinite(ctx_use[:, 0]).sum() >= 1 or np.isfinite(ctx_use[:, 10]).sum() >= 1) else 0.0
        has_ecg = 1.0 if (np.isfinite(ctx_use[:, 16]).sum() >= 2 or np.isfinite(ctx_use[:, 22]).sum() >= 2) else 0.0
        has_ppg = 1.0 if np.isfinite(ctx_use[:, 15]).sum() >= 2 else 0.0
        has_rs = 1.0 if (np.isfinite(ctx_use[:, 4]).sum() >= 2 or np.isfinite(ctx_use[:, 6]).sum() >= 2) else 0.0
        has_causal = 1.0 if (np.isfinite(ctx_use[:, 24:44]).sum() >= 4 or np.isfinite(fut_ctrl).sum() >= 4) else 0.0
        mod_vec6 = np.array([has_abp, has_cuff, has_ecg, has_ppg, has_rs, has_causal], dtype=np.float32)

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
            "fut_ctrl": torch.from_numpy(fut_ctrl),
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

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec_i, rel_t = int(self.origins[idx, 0]), int(self.origins[idx, 1])
        if not self.return_pair:
            return self._build_single_item(rec_i, rel_t, idx)

        rec_len = int(self.offsets[rec_i + 1] - self.offsets[rec_i])
        shift = int(self.pair_shifts[int(np.random.randint(0, len(self.pair_shifts)))])
        # Build paired rolling origins (t_a < t_b = t_a + shift) on the EXACT SAME patient stay!
        if rel_t + shift + self.hor_len <= rec_len:
            t_a, t_b, pair_ok = rel_t, rel_t + shift, 1.0
        elif rel_t - shift >= self.origin_ctx_len:
            t_a, t_b, pair_ok = rel_t - shift, rel_t, 1.0
        else:
            t_a, t_b, pair_ok = rel_t, rel_t, 0.0

        # Match mode & future policy across the pair so rolling velocity compares apples-to-apples!
        r = float(np.random.rand())
        eff = "inv_causal" if r < 0.55 else ("cuff_ecg" if r < 0.78 else ("bp_no_ecg" if r < 0.92 else "minimal_ward"))
        rf = float(np.random.rand())
        p_past = self.past_only_prob
        p_full = p_past + 0.58 * (1.0 - p_past)
        fpol = "past_only" if rf < p_past else ("planned_full" if rf < p_full else "planned_partial")
        item_a = self._build_single_item(rec_i, t_a, idx, forced_eff_mode=eff, forced_fut_policy=fpol)
        item_b = self._build_single_item(rec_i, t_b, idx + 1, forced_eff_mode=eff, forced_fut_policy=fpol)
        return {"a": item_a, "b": item_b, "pair_valid": torch.tensor(pair_ok, dtype=torch.float32)}


def collate_paired_v3(samples: list[dict[str, Any]]) -> dict[str, Tensor]:
    """Flatten `P` rolling pairs into `[a_0, b_0, a_1, b_1, ...]` (`B = 2P`) for ONE batched forward pass!"""
    flat = []
    p_valid = []
    for s in samples:
        flat.append(s["a"])
        flat.append(s["b"])
        p_valid.append(s["pair_valid"])
    keys = flat[0].keys()
    batch = {k: torch.stack([it[k] for it in flat], dim=0) for k in keys}
    batch["pair_valid"] = torch.stack(p_valid, dim=0)  # [P]
    return batch


def _ham_v3_rolling_phase_loss(
    out: dict[str, Tensor],
    batch: dict[str, Tensor],
) -> Tensor:
    """Direct Rolling Phase-Alignment & Anti-Echo Loss on paired origins `(t_a, t_b = t_a + k)`.

    Directly attacks the exact rolling-overlay lag failure mode:
      - `v_true(h) = y_b(h) - y_a(h)` (true change at lead `h` as origin rolls forward by `k`)
      - `v_pred(h) = y_hat_b(h) - y_hat_a(h)` (predicted rolling forecast change)
      - `v_echo    = last_b - last_a` (what a lazy right-shifted echo outputs!)
    Aligns `v_pred(h)` to `v_true(h)` (3x weighted on genuine moves & turning points where `v_true`
    and `v_echo` diverge!) and explicitly penalizes echoing `v_echo` in the wrong direction.
    """
    if "pair_valid" not in batch:
        return torch.zeros((), device=out["q21"].device)
    pv = batch["pair_valid"].float() > 0.5  # [P]
    if pv.sum() < 2:
        return torch.zeros((), device=out["q21"].device)

    med = out["q21"].float()[:, :, 10]       # [2P, H]
    y_map = batch["y_6"].float()[:, :, 0]    # [2P, H]
    m_map = batch["y_6_mask"].float()[:, :, 0]
    last_m = out["clean_last_map"].detach().float()  # [2P]
    H = med.shape[1]

    med_a, med_b = med[0::2][pv], med[1::2][pv]
    y_a, y_b = y_map[0::2][pv], y_map[1::2][pv]
    m_a, m_b = m_map[0::2][pv], m_map[1::2][pv]
    v_echo = (last_m[1::2][pv] - last_m[0::2][pv]).clamp(-60.0, 60.0)  # [Pv]

    h_fracs = (0.06, 0.17, 0.33, 0.50, 0.75, 1.0)
    h_idxs = sorted({min(H - 1, max(0, int(round(f * H)) - 1)) for f in h_fracs})
    acc = torch.zeros((), device=med.device)
    n_ok = 0
    for hi in h_idxs:
        ok = (m_a[:, hi] > 0.5) & (m_b[:, hi] > 0.5)
        if ok.sum() < 2:
            continue
        vt = (y_b[ok, hi] - y_a[ok, hi]).clamp(-70.0, 70.0)
        vp = (med_b[ok, hi] - med_a[ok, hi]).clamp(-70.0, 70.0)
        ve = v_echo[ok]

        # Turning / shock divergence mask: where true velocity disagrees with right-shifted echo!
        div = torch.abs(vt - ve)
        is_turn = (div >= 6.0) | ((vt * ve) < -12.0)
        w = 1.0 + 1.5 * (torch.abs(vt) >= 6.0).float() + 1.5 * is_turn.float()
        l_hub = (F.smooth_l1_loss(vp, vt, beta=2.5, reduction="none") * w).mean() / 10.0

        # Anti-echo directional margin when echo points opposite to true change!
        opp = (vt * ve < -16.0) & (torch.abs(vt) >= 6.0)
        if opp.any():
            # Penalize vp having the same sign as stale ve instead of vt!
            wrong_echo = F.relu(-(vp[opp] * torch.sign(vt[opp]))) / 10.0
            l_anti = wrong_echo.mean()
        else:
            l_anti = torch.zeros((), device=med.device)

        # Zero-lag rolling velocity cosine correlation across pairs in batch
        if ok.sum() >= 4:
            vtc = vt - vt.mean()
            vpc = vp - vp.mean()
            cos = (vtc * vpc).sum() / (torch.sqrt((vtc * vtc).sum().clamp_min(1e-3) * (vpc * vpc).sum().clamp_min(1e-3)) + 1e-4)
            l_cos = 0.35 * (1.0 - cos)
        else:
            l_cos = torch.zeros((), device=med.device)

        acc = acc + l_hub + 0.50 * l_anti + l_cos
        n_ok += 1
    return acc / max(n_ok, 1)


@torch.no_grad()
def eval_ham_v3_mode(
    model: nn.Module,
    ds: SwinusHAMv3Dataset,
    device: torch.device,
    batch_size: int = 24,
    corrupt: str = "none",
    cadence_s: int = 10,
) -> dict[str, Any]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    q7_l, sbp_l, dbp_l, hr7_l, ecg7_l, ev_l, stp_l, nad_l, tk_l = [], [], [], [], [], [], [], [], []
    ym_l, mm_l, yhr_l, mhr_l, yecg_l, mecg_l, evy_l, evm_l, anc_l, rmean_l, pid_l = (
        [], [], [], [], [], [], [], [], [], [], [],
    )
    for b in loader:
        x44 = b["x44"].to(device, non_blocking=True)
        fc = b["fut_ctrl"].to(device, non_blocking=True)
        mv = b["mod_vec6"].to(device, non_blocking=True)
        a8 = b["anchors8"].to(device, non_blocking=True)
        mc = b["mode_cuff"].to(device, non_blocking=True)
        dt = b["dt_cuff"].to(device, non_blocking=True)
        if corrupt == "noise":
            x44 = torch.randn_like(x44) * 15.0 + 80.0
            a8 = torch.randn_like(a8) * 15.0 + 80.0
            fc = torch.full_like(fc, float("nan"))
        elif corrupt == "zero":
            x44 = torch.zeros_like(x44)
            a8 = torch.zeros_like(a8)
            fc = torch.full_like(fc, float("nan"))
        elif corrupt == "mismatch":
            x44 = torch.roll(x44, shifts=1, dims=0)
            a8 = torch.roll(a8, shifts=1, dims=0)
            mv = torch.roll(mv, shifts=1, dims=0)
            fc = torch.roll(fc, shifts=1, dims=0)
        elif corrupt == "shuffled":
            perm = torch.randperm(x44.shape[-1], device=device)
            x44 = x44[:, :, perm]
            fc = torch.full_like(fc, float("nan"))
        elif corrupt == "prior_only":
            x44 = torch.full_like(x44, float("nan"))
            fc = torch.full_like(fc, float("nan"))
            mv = torch.zeros_like(mv)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x44, mv, a8, mc, dt, fut_ctrl=fc)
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
        np.where(mm > 0.5, ym, np.nan), q7, anc_map, evy[:, :6], evm[:, :6], pids, ym.shape[1],
        hypo_probs_override=evp[:, :6],
    )
    res["hr_mae"] = round(float(np.abs(hr7[:, :, 3] - yhr)[mhr > 0.5].mean()), 4) if (mhr > 0.5).any() else float("nan")
    for j, nm in enumerate(("st_mv", "qrs_ms", "rmssd_ms", "ptt_ms")):
        mj = mecg[:, :, j] > 0.5
        res[f"{nm}_mae"] = round(float(np.abs(ecg7[:, :, j, 3] - yecg[:, :, j])[mj].mean()), 4) if mj.any() else float("nan")

    H = ym.shape[1]
    med = q7[:, :, 3]
    step_min = cadence_s / 60.0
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
            res[f"r_antic_{lbl}"] = round(float(((rt - rt.mean()) * (rp - rp.mean())).sum() / denom), 4) if denom > 1e-8 else 0.0
            big = np.abs(dy_t) >= 8.0
            res[f"dir_acc_ge8_{lbl}"] = round(float(np.mean(np.sign(dy_p[big]) == np.sign(dy_t[big]))), 4) if big.sum() >= 10 else 0.0
        else:
            res[f"r_antic_{lbl}"] = 0.0
            res[f"dir_acc_ge8_{lbl}"] = 0.0

    nad_errs, c65_q25_errs = [], []
    q25 = q7[:, :, 1]
    for i in range(len(ym)):
        if anc_map[i] < 70.0 or (mm[i] > 0.5).sum() < H // 2:
            continue
        yi = np.where(mm[i] > 0.5, ym[i], np.nan)
        below = np.flatnonzero(np.isfinite(yi) & (yi < 65.0))
        if len(below) < 2:
            continue
        nad_errs.append(abs(float(np.argmax(nad[i]) + 1) * step_min - float(np.nanargmin(yi) + 1) * step_min))
        cr = np.flatnonzero(q25[i] < 65.0)
        if len(cr) > 0:
            c65_q25_errs.append(abs(float(cr[0] + 1) * step_min - float(below[0] + 1) * step_min))
    res["nadir_t_mae_min"] = round(float(np.mean(nad_errs)), 2) if nad_errs else None
    res["cross65_q25_t_mae_min"] = round(float(np.mean(c65_q25_errs)), 2) if c65_q25_errs else None
    t_grid = np.linspace(0.0, 1.0, H, dtype=np.float32)[None, :]
    med_chord = med[:, :1] * (1.0 - t_grid) + med[:, -1:] * t_grid
    res["med_curv_mmhg"] = round(float(np.median(np.max(np.abs(med - med_chord), axis=1))), 2)
    if H >= 3:
        mean_curve = med.mean(axis=0)
        glitch = np.abs(mean_curve[1:-1] - 0.5 * (mean_curve[:-2] + mean_curve[2:]))
        res["max_step_glitch_mmhg"] = round(float(glitch.max()), 3)
        res["max_step_glitch_idx"] = int(np.argmax(glitch) + 1)
    if tk_l:
        tk_all = np.concatenate(tk_l, axis=0)
        tk_chord = tk_all[:, :, :1] * (1.0 - t_grid[:, None, :]) + tk_all[:, :, -1:] * t_grid[:, None, :]
        real_curvs = [
            float(np.max(np.abs(ym[i] - (ym[i, 0] * (1.0 - t_grid[0]) + ym[i, -1] * t_grid[0]))[mm[i] > 0.5]))
            for i in range(0, len(ym), max(1, len(ym) // 500)) if (mm[i] > 0.5).mean() > 0.85
        ]
        real_curv = float(np.median(real_curvs)) if real_curvs else 10.0
        res["traj_curv_ratio"] = round(float(np.median(np.max(np.abs(tk_all - tk_chord), axis=2))) / max(real_curv, 1.0), 3)
    return res


@torch.no_grad()
def eval_pharmacodynamic_counterfactuals(
    model: nn.Module,
    ds_planned: SwinusHAMv3Dataset,
    device: torch.device,
    n_samples: int = 96,
) -> dict[str, float]:
    """Verify learned counterfactual physiology on unseen `val` stays (zero synthetic training bias!):
      - Adding `+6` Vasopressor in `fut_ctrl` vs `0` -> expected positive `ΔMAP`!
      - Ramping `+2.5 µg/mL` Propofol Ct in `fut_ctrl` vs `0` -> expected negative `ΔMAP`!
      - Dialing `+1.5%` Inspired Volatile Agent in `fut_ctrl` vs `0` -> expected negative `ΔMAP`!
    """
    model.eval()
    idxs = np.linspace(0, max(0, len(ds_planned) - 1), min(n_samples, len(ds_planned)), dtype=int).tolist()
    if not idxs:
        return {}
    sub = [ds_planned[i] for i in idxs]
    x44 = torch.stack([b["x44"] for b in sub]).to(device)
    mv = torch.stack([b["mod_vec6"] for b in sub]).to(device)
    mv[:, 5] = 1.0
    a8 = torch.stack([b["anchors8"] for b in sub]).to(device)
    mc = torch.stack([b["mode_cuff"] for b in sub]).to(device)
    dt = torch.stack([b["dt_cuff"] for b in sub]).to(device)
    H = sub[0]["fut_ctrl"].shape[-1]
    base_fc = torch.full((len(sub), N_FUT_CTRL, H), float("nan"), device=device)

    def _run(fc: Tensor) -> np.ndarray:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x44, mv, a8, mc, dt, fut_ctrl=fc)
        return out["q21"][:, :, 10].float().cpu().numpy()

    # Baseline: flat 0 planned drugs
    fc_zero = base_fc.clone()
    fc_zero[:, [1, 5, 6], :] = 0.0  # PROPOFOL_CT (k=1), INSP_AGENT (k=5), VASOPRESSOR (k=6)
    m_base = _run(fc_zero)
    h_mid = min(H - 1, max(1, H // 3))

    out_cf: dict[str, float] = {}
    for nm, k_slot, val in [("pressor_plus6", 6, 6.0), ("propofol_ct_plus2p5", 1, 2.5), ("insp_agent_plus1p5", 5, 1.5)]:
        fc_t = fc_zero.clone()
        fc_t[:, k_slot, :] = val
        m_cf = _run(fc_t)
        out_cf[f"cf_{nm}_dmap_mmhg"] = round(float(np.median(m_cf[:, h_mid:] - m_base[:, h_mid:])), 3)
    return out_cf


def build_ham_v3_model(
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
    edge_mixer: str = "standard",
    ark_kv_frac: float = 0.15,
    moe_experts: int = 8,
    moe_top_k: int = 2,
    smooth_step_pos: bool = True,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    if arch == "ham_v3_timestral":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from timestral import load_model

        base_ts = load_model(hf_repo, device="cpu", dtype=torch.float32, local_files_only=True)
        model = SwinusHAMv3Timestral(backbone=base_ts, hor_len=hor_len, d_refine=d_model, smooth_step_pos=smooth_step_pos).to(device)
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

    if arch == "ham_v3_chronos3_dora":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from chronos import BaseChronosPipeline

        pipe = BaseChronosPipeline.from_pretrained(hf_repo, device_map="cpu", dtype=torch.float32, local_files_only=True)
        model = SwinusHAMv3Chronos3DoRA(backbone=pipe.model, hor_len=hor_len, d_refine=d_model, smooth_step_pos=smooth_step_pos).to(device)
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

    if arch == "ham_v3_edge":
        model = SwinusHAMv3Edge(
            ctx_len=ctx_len, hor_len=hor_len, patch_len=patch_len,
            d_model=d_model, depth=depth, n_heads=n_heads, drop=drop,
            edge_mixer=edge_mixer, ark_kv_frac=ark_kv_frac,
            moe_experts=moe_experts, moe_top_k=moe_top_k,
            smooth_step_pos=smooth_step_pos,
        ).to(device)
        return model, [{"named_params": list(model.named_parameters()), "group_tag": "head"}]

    raise ValueError(f"Unknown HAM-v3 arch: {arch}")


def load_ham_v3_checkpoint(ckpt_path: Path, device: torch.device) -> nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    use_smooth = any(k.endswith("hor_dec.step_pos_proj.weight") for k in ck["state_dict"].keys())
    mod, _ = build_ham_v3_model(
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
        edge_mixer=str(cfg.get("edge_mixer", "standard")),
        ark_kv_frac=float(cfg.get("ark_kv_frac", 0.15)),
        moe_experts=int(cfg.get("moe_experts", 8)),
        moe_top_k=int(cfg.get("moe_top_k", 2)),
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
    ap.add_argument("--arch", choices=("ham_v3_timestral", "ham_v3_chronos3_dora", "ham_v3_edge"), required=True)
    ap.add_argument("--hf-repo", type=str, default="mistralai/Timestral-209M")
    ap.add_argument("--init-from-v2-ckpt", type=Path, default=None, help="Warm-start from matching HAM-v2 checkpoint!")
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
    ap.add_argument("--edge-mixer", choices=("standard", "fox", "fox_plus", "fox_plus_loop", "ark", "ark_mha", "fox_moe"), default="standard")
    ap.add_argument("--ark-kv-frac", type=float, default=0.15)
    ap.add_argument("--moe-experts", type=int, default=8)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--moe-aux-w", type=float, default=0.02)
    ap.add_argument("--drop", type=float, default=0.08)
    ap.add_argument("--train-last-layers", type=int, default=6)
    ap.add_argument("--dora-rank", type=int, default=16)
    ap.add_argument("--dora-alpha", type=float, default=32.0)
    ap.add_argument("--dora-scope", choices=("attn", "all"), default="attn")
    ap.add_argument("--dora-dropout", type=float, default=0.05)
    ap.add_argument("--batch-pairs", type=int, default=6, help="Number of paired rolling origins per micro-batch (B = 2 * batch_pairs)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--head-lr", type=float, default=3.5e-4)
    ap.add_argument("--dora-lr", type=float, default=1.2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--anchor-wd", type=float, default=0.20)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="cautious_normuon")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--ema-decay", type=float, default=0.990)
    ap.add_argument("--calib-w", type=float, default=0.08)
    ap.add_argument("--antilag-w", type=float, default=0.50)
    ap.add_argument("--timing-w", type=float, default=0.40)
    ap.add_argument("--phase-w", type=float, default=0.25, help="Weight on paired rolling phase-alignment & anti-echo loss!")
    ap.add_argument("--past-only-prob", type=float, default=0.65, help="Fraction of training batches strictly past-only (closes past-only CRPS gap vs HAM-v2!)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)

    pair_shifts = (18, 30, 45) if args.cadence_s == 10 else ((5, 10, 15) if args.hor_len <= 60 else (15, 30, 45))
    train_ctx_len = max(int(args.ctx_len), int(args.teacher_ctx_len)) if args.teacher_ckpt is not None else int(args.ctx_len)
    ds_tr = SwinusHAMv3Dataset(
        store_dir=args.store_dir, split="train", ctx_len=train_ctx_len,
        origin_ctx_len=(args.origin_ctx_len or args.ctx_len), hor_len=args.hor_len,
        stride=args.train_stride, max_origins_per_rec=args.train_max_origins_per_rec,
        mode="any_subset", cuff_interval_steps=args.cuff_interval_steps,
        return_pair=True, pair_shifts=pair_shifts, past_only_prob=args.past_only_prob, gate=gate, seed=args.seed,
    )
    w_tr = ds_tr.patient_importance_weights()
    sampler = WeightedRandomSampler(torch.from_numpy(w_tr), num_samples=max(len(ds_tr), args.batch_pairs * 16), replacement=True)
    loader = DataLoader(
        ds_tr, batch_size=args.batch_pairs, sampler=sampler,
        num_workers=3, pin_memory=True, drop_last=True, collate_fn=collate_paired_v3,
    )

    model, specs = build_ham_v3_model(
        arch=args.arch, hf_repo=args.hf_repo, ctx_len=args.ctx_len, hor_len=args.hor_len,
        d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, patch_len=args.patch_len,
        drop=args.drop, train_last_layers=args.train_last_layers, dora_rank=args.dora_rank,
        dora_alpha=args.dora_alpha, dora_scope=args.dora_scope, dora_dropout=args.dora_dropout, device=device,
        edge_mixer=args.edge_mixer, ark_kv_frac=args.ark_kv_frac,
        moe_experts=args.moe_experts, moe_top_k=args.moe_top_k,
    )
    ark_ctrl = ArkRouterLossController(target_kv_frac=args.ark_kv_frac) if args.edge_mixer in ("ark", "ark_mha") else None
    if args.init_from_v2_ckpt is not None:
        ck_v2 = torch.load(args.init_from_v2_ckpt, map_location="cpu", weights_only=False)
        miss, unexp = model.load_state_dict(ck_v2["state_dict"], strict=False)
        print(f"[{args.model_name}] Warm-started from {args.init_from_v2_ckpt.name}: missing={len(miss)} (expected fut_ctrl_net), unexp={len(unexp)}", flush=True)

    teacher = load_ham_v3_checkpoint(args.teacher_ckpt, device) if args.teacher_ckpt is not None else None
    lr_map = {"backbone": args.lr, "dora": args.dora_lr, "head": args.head_lr}
    opt_specs = [{"named_params": s["named_params"], "lr": lr_map[s["group_tag"]], "group_tag": s["group_tag"]} for s in specs if s["named_params"]]
    n_tot = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.model_name}] arch={args.arch} total={n_tot/1e6:.2f}M trainable={n_tr/1e6:.2f}M train_orig={len(ds_tr)} phase_w={args.phase_w} shifts={pair_shifts}", flush=True)

    opt = build_optimizer(
        opt_specs, optimizer_name=args.optimizer, weight_decay=args.weight_decay,
        muon_lr_mult=args.muon_lr_mult,
        anchor_wd=(args.anchor_wd if args.arch in ("ham_v3_timestral", "ham_v3_chronos3_dora") else 0.0),
        tag=args.model_name,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    ema_shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad} if args.ema_decay > 0.0 else None

    val_modes = {}
    for m_nm in ("inv_causal", "inv_planned", "inv_vitals_only", "cuff_ecg", "bp_no_ecg"):
        val_modes[m_nm] = SwinusHAMv3Dataset(
            store_dir=args.store_dir, split="val", ctx_len=args.ctx_len,
            origin_ctx_len=(args.origin_ctx_len or args.ctx_len), hor_len=args.hor_len,
            stride=args.val_stride, max_origins_per_rec=24, mode=m_nm,
            cuff_interval_steps=args.cuff_interval_steps, return_pair=False, gate=gate, seed=args.seed,
        )

    best_score = float("inf")
    best_comp_bp = float("inf")
    best_val_dict: dict[str, Any] = {}
    best_cf_dict: dict[str, float] = {}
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
        warm = min(180, max(30, args.steps // 12))
        sc = float(step) / float(warm) if step <= warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc

        model.train()
        opt.zero_grad(set_to_none=True)
        acc_loss, acc_phase = 0.0, 0.0
        parts_last: dict[str, float] = {}
        ok_step = True

        for _ in range(args.grad_accum):
            b = {k: v.to(device, non_blocking=True) for k, v in _next().items()}
            t_out = None
            x44_stu = b["x44"][:, :, -args.ctx_len :] if b["x44"].shape[-1] > args.ctx_len else b["x44"]
            dt_cuff_stu = b["dt_cuff"].clamp(max=float(args.ctx_len)) if b["x44"].shape[-1] > args.ctx_len else b["dt_cuff"]
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    t_out = teacher(b["x44"], b["mod_vec6"], b["anchors8"], b["mode_cuff"], b["dt_cuff"], fut_ctrl=b["fut_ctrl"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x44_stu, b["mod_vec6"], b["anchors8"], b["mode_cuff"], dt_cuff_stu, fut_ctrl=b["fut_ctrl"])
                loss_v2, parts_last = _ham_v2_antilag_loss(
                    out, b, calib_w=args.calib_w, antilag_w=args.antilag_w, timing_w=args.timing_w,
                    teacher_out=t_out, kd_weight=(args.kd_weight if teacher is not None else 0.0),
                )
                l_phase = _ham_v3_rolling_phase_loss(out, b)
                loss = loss_v2 + float(args.phase_w) * l_phase
                if ark_ctrl is not None:
                    l_ark, ark_stats = ark_ctrl.compute(model, update_lambda=True)
                    loss = loss + l_ark
                    parts_last.update(ark_stats)
                if args.edge_mixer == "fox_moe":
                    l_moe, moe_stats = compute_moe_aux_loss(model, aux_weight=args.moe_aux_w)
                    loss = loss + l_moe
                    parts_last.update(moe_stats)
            if not torch.isfinite(loss):
                ok_step = False
                break
            (loss / float(args.grad_accum)).backward()
            acc_loss += float(loss.item()) / float(args.grad_accum)
            acc_phase += float(l_phase.item()) / float(args.grad_accum)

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
            ark_msg = ""
            if ark_ctrl is not None and "ark_kv_frac" in parts_last:
                ark_msg = f" ark_kv={parts_last['ark_kv_frac']:.3f} ark_kl={parts_last['ark_kl']:.3f} lam={parts_last['ark_lam']:.2f}"
            elif args.edge_mixer == "fox_moe" and "moe_bal" in parts_last:
                ark_msg = f" moe_bal={parts_last['moe_bal']:.3f} moe_ent={parts_last['moe_ent']:.3f}"
            print(
                f"  [{args.model_name}] step={step}/{args.steps} loss={acc_loss:.4f} map={parts_last.get('map',0):.3f} "
                f"antilag={parts_last.get('antilag',0):.3f} timing={parts_last.get('timing',0):.3f} phase={acc_phase:.3f}{ark_msg} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            with _use_ema_weights(model, ema_shadow):
                ev_res = {
                    nm: eval_ham_v3_mode(model, vds, device, batch_size=max(16, args.batch_pairs * 2), cadence_s=args.cadence_s)
                    for nm, vds in val_modes.items()
                }
                cf_res = eval_pharmacodynamic_counterfactuals(model, val_modes["inv_planned"], device)
            inv_c = ev_res["inv_causal"]
            inv_p = ev_res["inv_planned"]
            inv_v = ev_res["inv_vitals_only"]
            cuff = ev_res["cuff_ecg"]
            # Selection remains strictly anchored on PAST-ONLY COMP_BP (fair apples-to-apples vs HAM-v2!) + planned gain!
            comp_bp = 0.60 * float(inv_c["crps"]) + 0.40 * float(cuff["crps"])
            sel_score = comp_bp - 0.15 * float(inv_c["r_antic_mid"]) - 0.15 * float(inv_c["r_antic_full"]) - 0.15 * max(0.0, float(inv_c["crps"]) - float(inv_p["crps"]))
            print(
                f"  [VAL {args.model_name}@{step}] PAST_COMP={comp_bp:.4f} | "
                f"INV_PAST(crps={inv_c['crps']:.4f} rA={inv_c['r_antic_mid']:.3f}/{inv_c['r_antic_full']:.3f} d8={inv_c['dir_acc_ge8_mid']:.3f} nadT={inv_c['nadir_t_mae_min']}m curv={inv_c.get('traj_curv_ratio',0):.2f}x glitch={inv_c.get('max_step_glitch_mmhg',0):.2f}) | "
                f"INV_PLANNED(crps={inv_p['crps']:.4f} rA={inv_p['r_antic_mid']:.3f}/{inv_p['r_antic_full']:.3f} d8={inv_p['dir_acc_ge8_mid']:.3f} nadT={inv_p['nadir_t_mae_min']}m) | "
                f"VIT={inv_v['crps']:.4f} CUFF={cuff['crps']:.4f} | CF={json.dumps(cf_res)}",
                flush=True,
            )
            history.append({"step": step, "comp_bp": round(comp_bp, 4), "sel_score": round(sel_score, 4), "val": ev_res, "cf": cf_res})
            if sel_score < best_score:
                best_score = sel_score
                best_comp_bp = comp_bp
                best_val_dict = ev_res
                best_cf_dict = cf_res
                with _use_ema_weights(model, ema_shadow):
                    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "arch": args.arch,
                        "schema": "unified_v4_causal_v3",
                        "step": step,
                        "best_comp_bp": best_comp_bp,
                        "best_sel_score": best_score,
                        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                        "state_dict": sd,
                    },
                    args.out_dir / f"{args.model_name}_best.pt",
                )

    best_ck = torch.load(args.out_dir / f"{args.model_name}_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["state_dict"], strict=False)
    ark_diag = None
    if args.edge_mixer in ("ark", "ark_mha"):
        model.eval()
        ark_blks = [m for m in model.modules() if isinstance(m, ArkRoutedAttentionBlock)]
        layer_kv_sum = [0.0 for _ in ark_blks]
        n_batches = 0
        high_shock_kv = 0.0
        steady_kv = 0.0
        n_hi, n_st = 0, 0
        dl_diag = DataLoader(val_modes["inv_causal"], batch_size=max(16, args.batch_pairs * 2), shuffle=False, num_workers=0)
        with torch.no_grad():
            for b_d in dl_diag:
                x44_d = b_d["x44"].to(device)
                _ = model(
                    x44_d, b_d["mod_vec6"].to(device), b_d["anchors8"].to(device),
                    b_d["mode_cuff"].to(device), b_d["dt_cuff"].to(device), fut_ctrl=None,
                )
                n_batches += 1
                # Compute patch-level MAP absolute delta + drug change activity to test clinical salience!
                P = int(getattr(model, "patch_len", 12))
                L = x44_d.shape[-1]
                pad_l = (P - (L % P)) % P
                map_p = F.pad(x44_d[:, 0, :], (pad_l, 0), value=float("nan")) if pad_l > 0 else x44_d[:, 0, :]
                map_p = map_p.view(x44_d.shape[0], -1, P)
                map_fin = torch.isfinite(map_p)
                map_hi = torch.where(map_fin, map_p, torch.full_like(map_p, -1e9)).amax(dim=-1)
                map_lo = torch.where(map_fin, map_p, torch.full_like(map_p, 1e9)).amin(dim=-1)
                patch_shock = torch.where(map_fin.any(dim=-1), (map_hi - map_lo).clamp_min(0.0), torch.zeros_like(map_hi))
                drug_raw = torch.nan_to_num(x44_d[:, [24, 26, 28, 31], :], nan=0.0).abs().sum(dim=1)
                drug_p = F.pad(drug_raw, (pad_l, 0)) if pad_l > 0 else drug_raw
                drug_p = drug_p.view(x44_d.shape[0], -1, P)
                drug_step = (drug_p.amax(dim=-1) - drug_p.amin(dim=-1)) > 0.05
                is_event = (patch_shock >= 8.0) | drug_step  # [B, N]
                mean_r_all = []
                for li, blk in enumerate(ark_blks):
                    if blk.last_router_probs is not None:
                        r_h = (blk.last_router_probs > blk.tau).float()  # [B, nkv, N]
                        layer_kv_sum[li] += float(r_h.mean().item())
                        mean_r_all.append(r_h.mean(dim=1))
                if mean_r_all:
                    r_patch = torch.stack(mean_r_all, dim=0).mean(dim=0)  # [B, N]
                    if bool(is_event.any()):
                        high_shock_kv += float(r_patch[is_event].sum().item())
                        n_hi += int(is_event.sum().item())
                    if bool((~is_event).any()):
                        steady_kv += float(r_patch[~is_event].sum().item())
                        n_st += int((~is_event).sum().item())
        ark_diag = {
            "target_kv_frac": round(float(args.ark_kv_frac), 4),
            "layer_kv_frac": [round(s / max(n_batches, 1), 4) for s in layer_kv_sum],
            "mean_kv_frac": round(sum(layer_kv_sum) / max(len(layer_kv_sum) * max(n_batches, 1), 1), 4),
            "event_patch_kv_frac": round(high_shock_kv / max(n_hi, 1), 4),
            "steady_patch_kv_frac": round(steady_kv / max(n_st, 1), 4),
            "event_vs_steady_ratio": round((high_shock_kv / max(n_hi, 1)) / max(steady_kv / max(n_st, 1), 1e-6), 3),
        }
        print(f"[{args.model_name}] ARK ROUTING DIAGNOSTIC: {json.dumps(ark_diag)}", flush=True)
    moe_diag = None
    if args.edge_mixer == "fox_moe":
        model.eval()
        moes = [m for m in model.modules() if isinstance(m, SparseSwiGLUMoE)]
        n_exp = moes[0].n_experts if moes else args.moe_experts
        reg_names = ("high_freq_spike", "med_ramp_swing", "low_freq_steady", "drug_bolus_step", "vent_step", "ecg_autonomic_shift")
        # Per-layer, per-regime expert probability sums (100% unbiased post-hoc measurement!)
        layer_reg_sum = [{rn: torch.zeros(n_exp) for rn in reg_names} for _ in moes]
        layer_reg_cnt = [{rn: 0 for rn in reg_names} for _ in moes]
        layer_all_sum = [torch.zeros(n_exp) for _ in moes]
        layer_all_cnt = [0 for _ in moes]
        dl_diag = DataLoader(val_modes["inv_causal"], batch_size=max(16, args.batch_pairs * 2), shuffle=False, num_workers=0)
        with torch.no_grad():
            for b_d in dl_diag:
                x44_d = b_d["x44"].to(device)
                _ = model(
                    x44_d, b_d["mod_vec6"].to(device), b_d["anchors8"].to(device),
                    b_d["mode_cuff"].to(device), b_d["dt_cuff"].to(device), fut_ctrl=None,
                )
                P = int(getattr(model, "patch_len", 12))
                L = x44_d.shape[-1]
                pad_l = (P - (L % P)) % P
                map_p = F.pad(x44_d[:, 0, :], (pad_l, 0), value=float("nan")) if pad_l > 0 else x44_d[:, 0, :]
                map_p = map_p.view(x44_d.shape[0], -1, P)
                m_fin = torch.isfinite(map_p)
                m_z = torch.where(m_fin, map_p, torch.zeros_like(map_p))
                m_hi = torch.where(m_fin, map_p, torch.full_like(map_p, -1e9)).amax(dim=-1)
                m_lo = torch.where(m_fin, map_p, torch.full_like(map_p, 1e9)).amin(dim=-1)
                m_rng = torch.where(m_fin.any(dim=-1), (m_hi - m_lo).clamp_min(0.0), torch.zeros_like(m_hi))
                # High-frequency intra-patch jaggedness (mean |second diff| when finite)
                d2_ok = m_fin[:, :, 2:] & m_fin[:, :, 1:-1] & m_fin[:, :, :-2]
                d2 = torch.where(d2_ok, (m_z[:, :, 2:] - 2.0 * m_z[:, :, 1:-1] + m_z[:, :, :-2]).abs(), torch.zeros_like(m_z[:, :, 2:]))
                hf_energy = d2.sum(dim=-1) / d2_ok.float().sum(dim=-1).clamp_min(1.0)
                # Medium-timescale monotonic ramp / swing: end-to-start shift >= 6 mmHg or range >= 8 mmHg
                med_ramp = m_rng >= 8.0
                high_freq = (hf_energy >= 2.5) & d2_ok.any(dim=-1)
                # Drug / anesthesia active step
                dr = torch.nan_to_num(x44_d[:, [24, 26, 28, 29, 31, 32], :], nan=0.0).abs().sum(dim=1)
                dr_p = (F.pad(dr, (pad_l, 0)) if pad_l > 0 else dr).view(x44_d.shape[0], -1, P)
                drug_step = (dr_p.amax(dim=-1) - dr_p.amin(dim=-1)) > 0.05
                # Ventilator active step
                vr = torch.nan_to_num(x44_d[:, [36, 37, 38, 39], :], nan=0.0).abs().sum(dim=1)
                vr_p = (F.pad(vr, (pad_l, 0)) if pad_l > 0 else vr).view(x44_d.shape[0], -1, P)
                vent_step = (vr_p.amax(dim=-1) - vr_p.amin(dim=-1)) > 0.5
                # ECG / autonomic shift (ST, QRS, RMSSD, PTT)
                er = torch.nan_to_num(x44_d[:, [17, 21, 22, 23], :], nan=0.0)
                er_p = (F.pad(er, (pad_l, 0)) if pad_l > 0 else er).view(x44_d.shape[0], 4, -1, P)
                ecg_shift = ((er_p[:, 2].amax(dim=-1) - er_p[:, 2].amin(dim=-1)) >= 0.04) | ((er_p[:, 1].amax(dim=-1) - er_p[:, 1].amin(dim=-1)) >= 8.0)
                low_steady = (m_rng < 3.0) & (~high_freq) & (~drug_step) & m_fin.any(dim=-1)
                reg_masks = {
                    "high_freq_spike": high_freq,
                    "med_ramp_swing": med_ramp,
                    "low_freq_steady": low_steady,
                    "drug_bolus_step": drug_step,
                    "vent_step": vent_step,
                    "ecg_autonomic_shift": ecg_shift,
                }
                for li, m in enumerate(moes):
                    if m.last_router_probs is None:
                        continue
                    pr = m.last_router_probs.detach().cpu()  # [B, N, E]
                    layer_all_sum[li] += pr.sum(dim=(0, 1))
                    layer_all_cnt[li] += int(pr.shape[0] * pr.shape[1])
                    for rn, mk in reg_masks.items():
                        mk_c = mk.detach().cpu()
                        if bool(mk_c.any()):
                            layer_reg_sum[li][rn] += pr[mk_c].sum(dim=0)
                            layer_reg_cnt[li][rn] += int(mk_c.sum().item())
        layers_out = []
        for li in range(len(moes)):
            base_p = (layer_all_sum[li] / max(layer_all_cnt[li], 1)).clamp_min(1e-6)
            reg_lifts = {}
            max_lift = 1.0
            top_pair = ""
            for rn in reg_names:
                if layer_reg_cnt[li][rn] < 20:
                    continue
                rp = layer_reg_sum[li][rn] / float(layer_reg_cnt[li][rn])
                lift = (rp / base_p).tolist()
                reg_lifts[rn] = [round(v, 3) for v in lift]
                best_e = int(max(range(n_exp), key=lambda e: lift[e]))
                if lift[best_e] > max_lift:
                    max_lift = lift[best_e]
                    top_pair = f"E{best_e}->{rn} ({lift[best_e]:.2f}x)"
            layers_out.append({
                "layer": li,
                "base_usage": [round(v, 4) for v in base_p.tolist()],
                "regime_lifts": reg_lifts,
                "strongest_specialist": top_pair,
            })
        moe_diag = {"n_experts": n_exp, "top_k": args.moe_top_k, "layers": layers_out}
        print(f"[{args.model_name}] UNBIASED MoE SPECIALIZATION DIAGNOSTIC: {json.dumps(moe_diag)}", flush=True)
    blind = {}
    for ctl in ("noise", "zero", "mismatch", "shuffled", "prior_only"):
        cr = eval_ham_v3_mode(model, val_modes["inv_causal"], device, batch_size=max(16, args.batch_pairs * 2), corrupt=ctl, cadence_s=args.cadence_s)
        blind[ctl] = round(float(cr["crps"]), 4)
    print(f"[{args.model_name}] BEST VAL + 5 BLIND CONTROLS: {json.dumps(blind)}", flush=True)

    metrics = {
        "model_name": args.model_name,
        "arch": args.arch,
        "schema": "unified_v4_causal_v3",
        "test_locked": True,
        "best_comp_bp": round(best_comp_bp, 4),
        "best_sel_score": round(best_score, 4),
        "config": {k: (str(v).split("/")[-1] if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "best_val": best_val_dict,
        "pharmacodynamic_counterfactuals": best_cf_dict,
        "blind_controls_inv_crps": blind,
        "ark_routing_diag": ark_diag,
        "moe_specialization_diag": moe_diag,
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"metrics_{args.model_name}_val.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[{args.model_name}] DONE best_comp_bp={best_comp_bp:.4f} best_sel_score={best_score:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
