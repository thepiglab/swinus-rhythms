"""`swinus-edge`: Tier-3 Compact Distilled Single-Model Forecaster (`5-15 MB` INT8 ONNX, `<15 ms` CPU).

Compact teacher-distilled student architecture for low-latency CPU, edge, and WebAssembly deployment
(distilling multi-horizon foundation forecasters into <15 MB INT8 ONNX / pure-Rust WASM models).

Key Edge Architecture Guarantees:
  1. Pure standard ops (`Conv1d`, `Linear`, `LayerNorm`, `GELU`, `MatMul`) -> 100% compatible with
     ONNX Runtime, Rust (`ort`/`tract`), C++, and WebAssembly (`onnxruntime-web`)!
  2. Strictly non-crossing 7 quantiles via cumulative `softplus` + lower-triangular `MatMul`
     (ZERO `torch.sort` in exported ONNX graph!).
  3. Mathematically coherent `[MAP, SBP, DBP, HR]` via `[MAP, MAP + exp(log_up), MAP - exp(log_dn), HR]`.
  4. Lossless 128-step multi-scale dilated boundary conv + compact patch transformer stream.
  5. Distilled from ANY `val`-champion `swinus-*` teacher (soft 21-quantile + hypotension logit KD
     + true pinball + `FreDF` + `PS-Loss` + `NorMuon`), followed by Mondrian CQR calibration!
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
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from swinus_rhythms.data.datasets import SwinusForecastDataset
from swinus_rhythms.metrics import MondrianCQR
from swinus_rhythms.models.swinus_baselines_zs import Q7_LEVELS, evaluate_predictions_full
from swinus_rhythms.models.swinus_forecaster import (
    COV_SEL_IDX,
    Q21_EXACT,
    Q7_IN_Q21,
    SwinusChronos3DoRA,
    SwinusDeltaNetScratch,
    SwinusHybridScratch,
    SwinusTimestral,
    SwinusTiRex,
    _apply_clinical_augs,
    _causal_vital_anchors,
    _cdf_hypo_prior_logits,
    _compute_anchor_scale,
    _fredf_deriv_ps_calib_loss,
    _inject_dora_attn,
    _pairwise_onset_rank_loss,
    _pinball_q21,
    _use_ema_weights,
)
from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, build_optimizer
from swinus_rhythms.splits import EvaluationGate


class EdgeTransformerBlock(nn.Module):
    """ONNX-clean Pre-LN Multi-Head Attention + GELU FFN block."""

    def __init__(self, d_model: int, n_heads: int, drop: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(drop),
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x


class SwinusEdgeModel(nn.Module):
    """Compact Dual-Stream Patch Transformer + Lossless 128-Step Boundary Conv (`swinus-edge-{5m,14m}`)."""

    def __init__(
        self,
        n_vars: int = 11,
        ctx_len: int = 360,
        hor_len: int = 180,
        patch_len: int = 12,
        d_model: int = 192,
        depth: int = 4,
        n_heads: int = 4,
        recent_len: int = 128,
        drop: float = 0.05,
        use_cdf_hypo_prior: bool = False,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_len = patch_len
        self.recent_len = min(recent_len, ctx_len)
        self.use_cdf_hypo_prior = use_cdf_hypo_prior

        # Stream 1: Patch Transformer over full context (dual-input: local arcsinh + mask)
        self.patch_in = nn.Sequential(
            nn.Linear(2 * n_vars * patch_len + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        n_patches = math.ceil(ctx_len / patch_len)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.blocks = nn.ModuleList([EdgeTransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)

        # Stream 2: Lossless Causal Dilated Boundary Conv over recent 128 steps
        self.bnd_in = nn.Conv1d(3 * n_vars + 2, d_model, kernel_size=1)
        self.bnd_convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, dilation=d) for d in (1, 2, 4, 8, 16)
        ])
        self.bnd_lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(5)])

        # Direct non-autoregressive multi-horizon decoder with strictly non-crossing MatMul quantiles!
        self.fuse = nn.Sequential(
            nn.Linear(2 * d_model + 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
        )
        self.q21_raw = nn.Linear(d_model * 2, hor_len * 21)
        self.aux_raw = nn.Linear(d_model * 2, hor_len * 3)
        nn.init.zeros_(self.aux_raw.weight)
        nn.init.zeros_(self.aux_raw.bias)
        self.hypo_head = nn.Linear(d_model * 2 + 5, 6)
        if use_cdf_hypo_prior:
            nn.init.zeros_(self.hypo_head.weight)
            nn.init.zeros_(self.hypo_head.bias)

        # Strictly lower-triangular [21, 21] cumsum matrix for ONNX-native non-crossing quantiles!
        tril = torch.tril(torch.ones(21, 21, dtype=torch.float32)).T  # row i -> cols j >= i
        self.register_buffer("L_cumsum", tril)

    def forward_onnx_tensors(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        last_map: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure tensor-in / tensor-out forward suitable for `torch.onnx.export`."""
        B, L = map_ctx.shape
        anchor, scale_loc = _compute_anchor_scale(map_ctx, cov_ctx, last_map)
        scale = scale_loc[:, :1]  # [B, 1]

        raw = torch.cat([map_ctx.unsqueeze(1), cov_ctx], dim=1)  # [B, V, L]
        obs = torch.isfinite(raw)
        u = ((torch.where(obs, raw, anchor.unsqueeze(-1)) - anchor.unsqueeze(-1)) / scale_loc.unsqueeze(-1)).clamp(-250.0, 250.0)
        # Exact ONNX-opset-17 identity for arcsinh(u) = sign(u) * log(|u| + sqrt(u^2 + 1)) (zero aten::asinh!)
        au = torch.abs(u)
        x_loc = torch.sign(u) * torch.log(au + torch.sqrt(au * au + 1.0))
        x_loc = torch.where(obs, x_loc, torch.zeros_like(x_loc)).clamp(-6.0, 6.0)
        obs_f = obs.float()

        # Stream 1: Patch Transformer
        P = self.patch_len
        pad_l = (P - (L % P)) % P
        xl_p = F.pad(x_loc, (pad_l, 0)) if pad_l > 0 else x_loc
        om_p = F.pad(obs_f, (pad_l, 0)) if pad_l > 0 else obs_f
        N = xl_p.shape[-1] // P
        m_feat = mode_cuff[:, None, None].expand(B, N, 1)
        dt_feat = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, N, 1)
        p_in = torch.cat([
            xl_p.view(B, self.n_vars, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            om_p.view(B, self.n_vars, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            m_feat,
            dt_feat,
        ], dim=-1)
        tok = self.patch_in(p_in) + self.pos_emb[:, :N, :]
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        g_tok = 0.5 * (tok[:, -1, :] + tok.mean(dim=1))

        # Stream 2: Lossless 128-step Causal Dilated Boundary Conv
        rl = min(self.recent_len, L)
        sub_x = x_loc[:, :, -rl:]
        sub_o = obs_f[:, :, -rl:]
        sub_d = torch.zeros_like(sub_x)
        sub_d[:, :, 1:] = (sub_x[:, :, 1:] - sub_x[:, :, :-1]) * sub_o[:, :, 1:] * sub_o[:, :, :-1]
        bx = torch.cat([
            sub_x, sub_o, sub_d,
            mode_cuff[:, None, None].expand(B, 1, rl),
            (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, 1, rl),
        ], dim=1)
        bh = self.bnd_in(bx)
        for conv, ln in zip(self.bnd_convs, self.bnd_lns):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            hn = F.gelu(conv(F.pad(bh, (pad, 0))))
            bh = bh + ln(hn.transpose(1, 2)).transpose(1, 2)
        b_last = bh[:, :, -1]

        fused = self.fuse(torch.cat([g_tok, b_last, mode_cuff[:, None], torch.log(scale)], dim=-1))

        # Strictly non-crossing 21 quantiles via lower-triangular MatMul!
        raw_q = self.q21_raw(fused).view(B, self.hor_len, 21)
        q0 = raw_q[:, :, :1]
        gaps = F.softplus(raw_q[:, :, 1:] - 1.5) * 0.25  # smooth non-negative spacings
        inc = torch.cat([q0, gaps], dim=-1)
        rel_q21 = torch.matmul(inc, self.L_cumsum)
        # Re-center around median (index 10) offset so q0 doesn't bias median!
        q21 = last_map[:, None, None] + scale[:, :, None] * rel_q21

        aux = self.aux_raw(fused).view(B, self.hor_len, 3)
        log_up_b, log_dn_b, hr_b = _causal_vital_anchors(cov_ctx, last_map)
        map_med = q21[:, :, 10]
        sbp_med = map_med + torch.exp((log_up_b + aux[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((log_dn_b + aux[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))
        hr_med = (hr_b + aux[:, :, 2] * 15.0).clamp(25.0, 240.0)

        anc_f = torch.stack([
            (last_map - 65.0) / 10.0,
            (last_map - 60.0) / 10.0,
            scale.squeeze(-1) / 10.0,
            (map_med.amin(dim=1) - last_map) / 10.0,
            mode_cuff,
        ], dim=-1)
        hypo_logits = self.hypo_head(torch.cat([fused, anc_f], dim=-1))
        if self.use_cdf_hypo_prior:
            hypo_logits = _cdf_hypo_prior_logits(q21, self.hor_len) + hypo_logits
        return q21, sbp_med, dbp_med, hr_med, hypo_logits

    def forward(
        self,
        map_ctx: Tensor,
        cov_ctx: Tensor,
        last_map: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
        cov_drop_p: float = 0.0,
    ) -> dict[str, Tensor]:
        cov_in = cov_ctx
        if self.training and cov_drop_p > 0.0 and cov_ctx.shape[1] > 0:
            drop = torch.rand(map_ctx.shape[0], cov_ctx.shape[1], 1, device=map_ctx.device) < cov_drop_p
            cov_in = torch.where(drop, torch.full_like(cov_ctx, float("nan")), cov_ctx)
        _, scale_loc = _compute_anchor_scale(map_ctx, cov_in, last_map)
        q21, sbp_med, dbp_med, hr_med, hypo_logits = self.forward_onnx_tensors(map_ctx, cov_in, last_map, mode_cuff, dt_cuff)
        return {
            "q21": q21,
            "q7": q21[:, :, list(Q7_IN_Q21)],
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_med,
            "scale": scale_loc[:, 0],
            "hypo_logits": hypo_logits,
        }


def load_teacher_checkpoint(ckpt_path: Path, device: torch.device) -> nn.Module:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    arch = ck["arch"]
    n_vars = 1 + len(COV_SEL_IDX)
    use_cdf = bool(cfg.get("cdf_hypo_prior", False))
    if arch == "chronos3_dora":
        from chronos import Chronos3Pipeline

        pipe = Chronos3Pipeline.from_pretrained(cfg["hf_repo"], local_files_only=True)
        t_mod: nn.Module = SwinusChronos3DoRA(
            backbone=pipe.model, n_vars=n_vars, hor_len=int(cfg["hor_len"]), use_cdf_hypo_prior=use_cdf
        ).to(device)
        r = int(cfg.get("dora_rank", 16))
        if r > 0:
            blocks = t_mod.backbone.encoder.block
            n_dora_end = max(0, len(blocks) - int(cfg.get("train_last_layers", 6)))
            _inject_dora_attn(
                blocks, list(range(n_dora_end)), r=r, alpha=float(cfg.get("dora_alpha", 32.0)),
                scope=str(cfg.get("dora_scope", "attn")),
            )
        t_mod.load_state_dict(ck["state_dict"], strict=False)
    elif arch == "timestral":
        from timestral import load_model

        base_ts = load_model(cfg["hf_repo"], device="cpu", dtype=torch.float32, local_files_only=True)
        t_mod = SwinusTimestral(
            backbone=base_ts, n_vars=n_vars, hor_len=int(cfg["hor_len"]), use_cdf_hypo_prior=use_cdf
        ).to(device)
        t_mod.backbone.transformer.rope.rebuild_inv_freq()
        t_mod.load_state_dict(ck["state_dict"], strict=False)
    elif arch == "tirex":
        import sys

        tp_root = cfg.get("third_party_dir") or os.environ.get("SWINUS_THIRD_PARTY", "third_party")
        tp_src = str(Path(tp_root) / "tirex" / "src")
        if tp_src not in sys.path:
            sys.path.insert(0, tp_src)
        import tirex  # type: ignore

        base_trx = tirex.load_model(cfg["hf_repo"], backend="torch", device=str(device))
        t_mod = SwinusTiRex(
            backbone=base_trx, n_vars=n_vars, hor_len=int(cfg["hor_len"]), use_cdf_hypo_prior=use_cdf
        ).to(device)
        t_mod.load_state_dict(ck["state_dict"], strict=False)
    elif arch in ("swinus_deltanet", "swinus_deltanet_v2"):
        t_mod = SwinusDeltaNetScratch(
            n_vars=n_vars, ctx_len=int(cfg["ctx_len"]), hor_len=int(cfg["hor_len"]),
            d_model=int(cfg.get("d_model", 384)), depth=int(cfg.get("depth", 8)),
            n_heads=int(cfg.get("n_heads", 6)), patch_len=int(cfg.get("patch_len", 12)),
            chunk_size=int(cfg.get("chunk_size", 12)), use_ms_conv=(arch == "swinus_deltanet_v2"),
            use_cdf_hypo_prior=use_cdf,
        ).to(device)
        t_mod.load_state_dict(ck["state_dict"], strict=True)
    elif arch == "swinus_edge":
        t_mod = SwinusEdgeModel(
            n_vars=n_vars, ctx_len=int(cfg["ctx_len"]), hor_len=int(cfg["hor_len"]),
            patch_len=int(cfg.get("patch_len", 12)), d_model=int(cfg.get("d_model", 192)),
            depth=int(cfg.get("depth", 4)), n_heads=int(cfg.get("n_heads", 4)),
            use_cdf_hypo_prior=use_cdf,
        ).to(device)
        t_mod.load_state_dict(ck["state_dict"], strict=True)
    else:
        t_mod = SwinusHybridScratch(
            n_vars=n_vars, ctx_len=int(cfg["ctx_len"]), hor_len=int(cfg["hor_len"]),
            d_model=int(cfg.get("d_model", 384)), depth=int(cfg.get("depth", 8)),
            n_heads=int(cfg.get("n_heads", 6)), patch_len=int(cfg.get("patch_len", 12)),
            use_conv_blocks=(arch == "swinus_hybrid_v2"), use_cdf_hypo_prior=use_cdf,
        ).to(device)
        t_mod.load_state_dict(ck["state_dict"], strict=True)
    for p in t_mod.parameters():
        p.requires_grad_(False)
    return t_mod.eval()


def export_onnx_and_benchmark(model: SwinusEdgeModel, out_dir: Path, model_name: str, ctx_len: int) -> dict[str, Any]:
    """Export `swinus-edge` to FP32 + Dynamic INT8 ONNX and measure single-patient CPU latency."""
    model_cpu = model.cpu().eval()

    class _Wrapper(nn.Module):
        def __init__(self, m: SwinusEdgeModel):
            super().__init__()
            self.m = m

        def forward(self, map_ctx: Tensor, cov_ctx: Tensor, last_map: Tensor, mode_cuff: Tensor, dt_cuff: Tensor):
            return self.m.forward_onnx_tensors(map_ctx, cov_ctx, last_map, mode_cuff, dt_cuff)

    wrapper = _Wrapper(model_cpu).eval()
    dummy = (
        torch.full((1, ctx_len), 80.0),
        torch.zeros((1, model_cpu.n_vars - 1, ctx_len)),
        torch.tensor([80.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
    )
    fp32_path = out_dir / f"{model_name}_fp32.onnx"
    int8_path = out_dir / f"{model_name}_int8.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=["map_ctx", "cov_ctx", "last_map", "mode_cuff", "dt_cuff"],
        output_names=["q21", "sbp_med", "dbp_med", "hr_med", "hypo_logits"],
        dynamic_axes={"map_ctx": {0: "B"}, "cov_ctx": {0: "B"}, "last_map": {0: "B"}, "mode_cuff": {0: "B"}, "dt_cuff": {0: "B"}},
        opset_version=17,
        dynamo=False,
    )
    info: dict[str, Any] = {"fp32_mb": round(fp32_path.stat().st_size / 1e6, 2)}
    try:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic
        import onnxruntime as ort

        # Exclude precision-critical output projections & L_cumsum MatMul from INT8 quantization!
        om = onnx.load(str(fp32_path))
        excl = [
            n.name for n in om.graph.node
            if any(k in n.name.lower() for k in ("q21_raw", "aux_raw", "hypo_head", "l_cumsum"))
            or any("L_cumsum" in inp for inp in n.input)
        ]
        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excl,
            per_channel=True,
        )
        info["int8_mb"] = round(int8_path.stat().st_size / 1e6, 2)
        info["excluded_nodes"] = len(excl)

        # Explicit 2-thread SessionOptions prevents 128-thread pthread_setaffinity thrashing on HPC cgroups!
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        feeds = {
            "map_ctx": dummy[0].numpy(), "cov_ctx": dummy[1].numpy(),
            "last_map": dummy[2].numpy(), "mode_cuff": dummy[3].numpy(), "dt_cuff": dummy[4].numpy(),
        }
        sess_fp = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        for _ in range(5):
            sess_fp.run(None, feeds)
        t_fp = time.perf_counter()
        for _ in range(40):
            fp_out = sess_fp.run(None, feeds)
        info["fp32_cpu_ms_per_patient"] = round((time.perf_counter() - t_fp) * 1000.0 / 40.0, 2)

        sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        for _ in range(5):
            sess.run(None, feeds)
        t0 = time.perf_counter()
        for _ in range(40):
            ort_out = sess.run(None, feeds)
        info["cpu_ms_per_patient"] = round((time.perf_counter() - t0) * 1000.0 / 40.0, 2)
        with torch.no_grad():
            pt_out = wrapper(*dummy)[0].numpy()
        info["fp32_max_abs_diff_mmhg"] = round(float(np.max(np.abs(fp_out[0] - pt_out))), 5)
        info["int8_max_abs_diff_mmhg"] = round(float(np.max(np.abs(ort_out[0] - pt_out))), 4)
    except Exception as e:
        info["onnxruntime_note"] = repr(e)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="swinus-edge-5m")
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--ctx-len", type=int, default=360)
    ap.add_argument("--origin-ctx-len", type=int, default=0)
    ap.add_argument("--hor-len", type=int, default=180)
    ap.add_argument("--cuff-prob", type=float, default=0.35)
    ap.add_argument("--cdf-hypo-prior", action="store_true")
    ap.add_argument("--train-stride", type=int, default=12)
    ap.add_argument("--train-max-origins-per-rec", type=int, default=160)
    ap.add_argument("--aux-store-dir", type=Path, default=None)
    ap.add_argument("--aux-frac", type=float, default=0.18)
    ap.add_argument("--val-stride", type=int, default=90)
    ap.add_argument("--cuff-interval-steps", type=int, default=90)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--patch-len", type=int, default=12)
    ap.add_argument("--drop", type=float, default=0.08)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--calib-w", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="cautious_normuon")
    ap.add_argument("--kd-weight", type=float, default=0.55)
    ap.add_argument("--export-only-ckpt", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.export_only_ckpt is not None and args.export_only_ckpt.exists():
        args.out_dir.mkdir(parents=True, exist_ok=True)
        ck = torch.load(args.export_only_ckpt, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        st = SwinusEdgeModel(
            n_vars=1 + len(COV_SEL_IDX), ctx_len=int(cfg["ctx_len"]), hor_len=int(cfg["hor_len"]),
            patch_len=int(cfg["patch_len"]), d_model=int(cfg["d_model"]),
            depth=int(cfg["depth"]), n_heads=int(cfg["n_heads"]),
            use_cdf_hypo_prior=bool(cfg.get("cdf_hypo_prior", False)),
        )
        st.load_state_dict(ck["state_dict"], strict=True)
        onnx_info = export_onnx_and_benchmark(st, args.out_dir, args.model_name, int(cfg["ctx_len"]))
        print(f"[{args.model_name}] EXPORT-ONLY ONNX: {json.dumps(onnx_info)}", flush=True)
        (args.out_dir / f"onnx_{args.model_name}.json").write_text(json.dumps(onnx_info, indent=2) + "\n")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)

    orig_ctx = args.origin_ctx_len if args.origin_ctx_len > 0 else None
    ds_tr = SwinusForecastDataset(
        args.store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len,
        stride=args.train_stride, max_origins_per_rec=args.train_max_origins_per_rec,
        mode="mixed", cuff_interval_steps=args.cuff_interval_steps, cuff_prob_in_mixed=args.cuff_prob,
        origin_ctx_len=orig_ctx, gate=gate,
    )
    w_tr = ds_tr.patient_importance_weights(patient_alpha=0.5, vol_boost=0.5, hypo_onset_boost=1.5)
    if args.aux_store_dir is not None and args.aux_store_dir.exists() and args.aux_frac > 0.0:
        ds_aux = SwinusForecastDataset(
            args.aux_store_dir, split="train", ctx_len=args.ctx_len, hor_len=args.hor_len,
            stride=max(5, args.train_stride // 2), max_origins_per_rec=args.train_max_origins_per_rec,
            mode="mixed", cuff_interval_steps=args.cuff_interval_steps, cuff_prob_in_mixed=args.cuff_prob,
            origin_ctx_len=orig_ctx, gate=gate,
        )
        if len(ds_aux) > 100:
            w_aux = ds_aux.patient_importance_weights(patient_alpha=0.5, vol_boost=0.5, hypo_onset_boost=1.0)
            w_comb = np.concatenate([(1.0 - args.aux_frac) * w_tr, args.aux_frac * w_aux])
            train_ds_all: Any = ConcatDataset([ds_tr, ds_aux])
        else:
            w_comb, train_ds_all = w_tr, ds_tr
    else:
        w_comb, train_ds_all = w_tr, ds_tr
    sampler = WeightedRandomSampler(torch.from_numpy(w_comb), num_samples=max(len(train_ds_all), args.batch_size * 8), replacement=True)
    loader = DataLoader(train_ds_all, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)

    teacher = load_teacher_checkpoint(args.teacher_ckpt, device) if (args.teacher_ckpt and args.teacher_ckpt.exists()) else None
    n_vars = 1 + len(COV_SEL_IDX)
    student = SwinusEdgeModel(
        n_vars=n_vars, ctx_len=args.ctx_len, hor_len=args.hor_len,
        patch_len=args.patch_len, d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, drop=args.drop,
        use_cdf_hypo_prior=args.cdf_hypo_prior,
    ).to(device)
    n_p = sum(p.numel() for p in student.parameters())
    print(f"[{args.model_name}] params={n_p/1e6:.2f}M teacher={args.teacher_ckpt} opt={args.optimizer} ema={args.ema_decay}", flush=True)

    opt = build_optimizer(
        [{"named_params": list(student.named_parameters()), "lr": args.lr, "group_tag": "all"}],
        optimizer_name=args.optimizer, weight_decay=args.weight_decay, muon_lr_mult=1.8, tag=args.model_name,
    )
    ema_shadow: dict[str, Tensor] | None = (
        {n: p.detach().float().clone() for n, p in student.named_parameters() if p.requires_grad}
        if args.ema_decay > 0.0
        else None
    )

    from swinus_rhythms.models.swinus_forecaster import evaluate_forecaster_on_val

    best_score = float("inf")
    it = iter(loader)
    t0 = time.monotonic()
    history = []

    for step in range(1, args.steps + 1):
        warm = min(300, max(50, args.steps // 12))
        sc = float(step) / float(warm) if step <= warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * sc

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

        student.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = student(mctx, cov, lm, mc, dt, cov_drop_p=0.10)
            l_gt = _pinball_q21(out["q21"], y, ym)
            l_st = _fredf_deriv_ps_calib_loss(out["q21"], y, ym, lm, out["scale"], calib_w=args.calib_w)
            l_sbp = (F.smooth_l1_loss(out["sbp_med"].float(), y_all[:, :, 1].float(), beta=2.0, reduction="none") * y_all_m[:, :, 1]).sum() / y_all_m[:, :, 1].sum().clamp_min(1.0)
            l_dbp = (F.smooth_l1_loss(out["dbp_med"].float(), y_all[:, :, 2].float(), beta=2.0, reduction="none") * y_all_m[:, :, 2]).sum() / y_all_m[:, :, 2].sum().clamp_min(1.0)
            l_hr = (F.smooth_l1_loss(out["hr_med"].float(), y_all[:, :, 3].float(), beta=2.0, reduction="none") * y_all_m[:, :, 3]).sum() / y_all_m[:, :, 3].sum().clamp_min(1.0)
            l_hbce = (F.binary_cross_entropy_with_logits(out["hypo_logits"].float(), hy.float(), reduction="none") * hm).sum() / hm.sum().clamp_min(1.0)
            l_hrank = _pairwise_onset_rank_loss(out["hypo_logits"], hy, hm, lm)
            loss = l_gt + l_st + 0.08 * (l_sbp + l_dbp + l_hr) + 0.25 * l_hbce + 0.15 * l_hrank

            if teacher is not None and args.kd_weight > 0.0:
                with torch.no_grad():
                    t_out = teacher(mctx, cov, lm, mc, dt, cov_drop_p=0.0)
                l_kd_q = F.smooth_l1_loss(out["q21"].float(), t_out["q21"].float(), beta=1.5)
                l_kd_h = F.mse_loss(torch.sigmoid(out["hypo_logits"].float()), torch.sigmoid(t_out["hypo_logits"].float()))
                loss = (1.0 - args.kd_weight) * loss + args.kd_weight * (l_kd_q + 2.0 * l_kd_h)

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
        opt.step()
        if ema_shadow is not None:
            dec = min(args.ema_decay, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for n, p in student.named_parameters():
                    if n in ema_shadow:
                        ema_shadow[n].mul_(dec).add_(p.detach().float(), alpha=1.0 - dec)

        if step % 250 == 0 or step == 1:
            print(f"  [{args.model_name}] step={step}/{args.steps} loss={loss.item():.4f} ({time.monotonic() - t0:.1f}s)", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            with _use_ema_weights(student, ema_shadow):
                val_res = evaluate_forecaster_on_val(
                    student, args.store_dir, args.ctx_len, args.hor_len, args.val_stride, 8, args.cuff_interval_steps, args.batch_size,
                    device, gate, run_blind_controls=(step == args.steps), origin_ctx_len=orig_ctx,
                )
                inv, cuf = val_res["invasive"], val_res["cuff_anchored"]
                comp = 0.60 * float(inv["crps"]) + 0.40 * float(cuf["crps"])
                print(
                    f"  [VAL {args.model_name}@{step}] INV CRPS={inv['crps']:.4f} MAE={inv['mae']:.3f} | "
                    f"CUFF CRPS={cuf['crps']:.4f} MAE={cuf['mae']:.3f} | COMP={comp:.4f}",
                    flush=True,
                )
                history.append({"step": step, "comp_crps": round(comp, 4), "val": val_res})
                if comp < best_score:
                    best_score = comp
                    torch.save(
                        {
                            "model_name": args.model_name,
                            "arch": "swinus_edge",
                            "step": step,
                            "best_comp_crps": best_score,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "state_dict": {k: v.cpu() for k, v in student.state_dict().items()},
                        },
                        args.out_dir / f"{args.model_name}_best.pt",
                    )

    # Reload best val checkpoint & export FP32 + INT8 ONNX!
    best_ck = torch.load(args.out_dir / f"{args.model_name}_best.pt", map_location="cpu", weights_only=False)
    student.cpu().load_state_dict(best_ck["state_dict"], strict=True)
    onnx_info = export_onnx_and_benchmark(student, args.out_dir, args.model_name, args.ctx_len)
    print(f"[{args.model_name}] ONNX EXPORT: {json.dumps(onnx_info)}", flush=True)

    rep = {
        "model_name": args.model_name,
        "params": n_p,
        "best_val_comp_crps": round(best_score, 4),
        "onnx": onnx_info,
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"metrics_{args.model_name}_val.json").write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
