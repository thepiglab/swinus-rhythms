"""Export `Swinus Rhythms HAM` models (`SwinusHAMEdgeModel` -> `SWH2`, `SwinusHAMWav14LModel` v2 -> `SWW2`)
to compact FP16 binary weights for `swinus_ham_wasm/` pure-Rust WebAssembly inference, with exact
PyTorch-vs-Rust parity reference vectors (and optional `CC BY 4.0` unseen-`val` 12-lead PTB-XL demo bundle!).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch

from swinus_rhythms.models.swinus_ham_trend import N_HAM_CH, SwinusHAMEdgeModel
from swinus_rhythms.models.swinus_ham_v2 import N_HAM44_CH, SwinusHAMv2Edge
from swinus_rhythms.models.swinus_ham_wav import N_WAV_CH, SwinusHAMWav14LModel


def _quantize_state_fp16(sd: dict[str, torch.Tensor], skip_keys: set[str]) -> tuple[list[tuple], dict[str, torch.Tensor]]:
    specs, deq = [], {}
    for name, w in sd.items():
        if name in skip_keys:
            deq[name] = w
            continue
        a = w.detach().float().cpu().numpy()
        if a.ndim >= 2:
            h = a.astype(np.float16)
            specs.append((name, "f16", list(a.shape), h.tobytes()))
            deq[name] = torch.from_numpy(h.astype(np.float32))
        else:
            specs.append((name, "f32", list(a.shape), a.astype(np.float32).tobytes()))
            deq[name] = torch.from_numpy(a.astype(np.float32))
    return specs, deq


def _write_bin(path: Path, magic: bytes, cfg: dict[str, Any], specs: list[tuple]) -> None:
    assert len(magic) == 4
    tensors, blobs, off = [], [], 0
    for name, dtype, shape, raw in specs:
        pad = (-len(raw)) % 4
        tensors.append({"name": name, "dtype": dtype, "shape": shape, "offset": off, "nbytes": len(raw)})
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    header = json.dumps({"config": cfg, "tensors": tensors}).encode("utf-8")
    header += b" " * ((-len(header)) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(magic)
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        for b in blobs:
            f.write(b)


def export_ham_trend_model(
    model: SwinusHAMEdgeModel,
    name: str,
    out_bin: Path,
    cuff_interval: int = 90,
    ref_dir: Path | None = None,
) -> dict[str, Any]:
    skip = {"L_cumsum_21", "L_cumsum_7", "lo5_buf", "hi5_buf"}
    sd = model.cpu().eval().state_dict()
    specs, deq = _quantize_state_fp16(sd, skip)
    cfg = {
        "name": name,
        "ctx_len": int(model.ctx_len),
        "hor_len": int(model.hor_len),
        "patch_len": int(model.patch_len),
        "d_model": int(model.blocks[0].ln1.normalized_shape[0]),
        "depth": int(len(model.blocks)),
        "n_heads": int(model.blocks[0].n_heads),
        "recent_len": int(model.recent_len),
        "cuff_interval": int(cuff_interval),
    }
    _write_bin(out_bin, b"SWH2", cfg, specs)

    info: dict[str, Any] = {"bin_mb": round(out_bin.stat().st_size / 1e6, 2), "cfg": cfg}
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        mq = SwinusHAMEdgeModel(
            ctx_len=cfg["ctx_len"], hor_len=cfg["hor_len"], patch_len=cfg["patch_len"],
            d_model=cfg["d_model"], depth=cfg["depth"], n_heads=cfg["n_heads"],
            recent_len=cfg["recent_len"], drop=0.0,
        ).eval()
        mq.load_state_dict(deq, strict=True)
        rng = np.random.default_rng(2026)
        x24 = (80.0 + rng.normal(0, 5.0, (N_HAM_CH, cfg["ctx_len"]))).astype(np.float32)
        x24[22] = rng.normal(0.02, 0.06, cfg["ctx_len"]).astype(np.float32)
        x24[7, : cfg["ctx_len"] // 2] = np.nan  # exercise NaN missingness handling!
        mv = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        a8 = np.array([80.0, 76.0, 0.02, 92.0, 34.0, 188.0, 120.0, 62.0], dtype=np.float32)
        mc = np.array([0.0], dtype=np.float32)
        dt = np.array([0.0], dtype=np.float32)
        with torch.no_grad():
            oq = mq.forward_onnx_tensors(
                torch.from_numpy(x24)[None], torch.from_numpy(mv)[None],
                torch.from_numpy(a8)[None], torch.from_numpy(mc), torch.from_numpy(dt),
            )
            of = model.forward_onnx_tensors(
                torch.from_numpy(x24)[None], torch.from_numpy(mv)[None],
                torch.from_numpy(a8)[None], torch.from_numpy(mc), torch.from_numpy(dt),
            )
        info["fp16_vs_fp32_max_abs"] = round(float((oq[0] - of[0]).abs().max().item()), 5)
        inp = np.concatenate([x24.ravel(), mv, a8, mc, dt]).astype(np.float32)
        out = np.concatenate([t.numpy().ravel() for t in oq]).astype(np.float32)
        inp.tofile(ref_dir / "ham_trend_in.f32")
        out.tofile(ref_dir / "ham_trend_out.f32")
    return info


def export_ham_v2_model(
    model: SwinusHAMv2Edge,
    name: str,
    out_bin: Path,
    cuff_interval: int = 90,
    ref_dir: Path | None = None,
    enforce_no_sinkhole: bool = True,
) -> dict[str, Any]:
    skip = {
        "hor_dec.W_up",
        "hor_dec.L_cumsum_21",
        "hor_dec.L_cumsum_7",
        "hor_dec.step_pos_basis",
        "hor_dec.step_pos_proj.weight",
        "hor_dec.step_pos_proj.bias",
        "lo5_buf",
        "hi5_buf",
    }
    model = model.cpu().eval()
    sd = dict(model.state_dict())
    # Materialize smooth Fourier step_pos -> dense [1, H, D] `hor_dec.step_pos` (100% SWH3 Rust WASM compatible!)
    with torch.no_grad():
        sp_dense = model.hor_dec.get_step_pos().detach().float().cpu()
    sd["hor_dec.step_pos"] = sp_dense
    for k_rm in ("hor_dec.step_pos_basis", "hor_dec.step_pos_proj.weight", "hor_dec.step_pos_proj.bias"):
        sd.pop(k_rm, None)
    specs, deq = _quantize_state_fp16(sd, skip)
    cfg = {
        "name": name,
        "ctx_len": int(model.ctx_len),
        "hor_len": int(model.hor_len),
        "patch_len": int(model.patch_len),
        "d_model": int(model.blocks[0].ln1.normalized_shape[0]),
        "depth": int(len(model.blocks)),
        "n_heads": int(model.blocks[0].n_heads),
        "recent_len": int(model.recent_len),
        "n_queries": int(model.hor_dec.n_queries),
        "cuff_interval": int(cuff_interval),
    }

    # Automatic No-Sinkhole Smoothness Gate on materialized `hor_dec.step_pos` + FP16 forward pass!
    sp_np = sp_dense[0].numpy()  # [H, D]
    row_norms = np.linalg.norm(sp_np, axis=-1)
    med_norm = float(np.median(row_norms))
    if sp_np.shape[0] >= 3:
        nb_diff = np.linalg.norm(sp_np[1:-1] - 0.5 * (sp_np[:-2] + sp_np[2:]), axis=-1)
        max_sp_jump_idx = int(np.argmax(nb_diff) + 1)
        max_sp_jump_ratio = float(nb_diff.max() / max(med_norm, 1e-6))
    else:
        max_sp_jump_idx, max_sp_jump_ratio = 0, 0.0

    mq = SwinusHAMv2Edge(
        ctx_len=cfg["ctx_len"], hor_len=cfg["hor_len"], patch_len=cfg["patch_len"],
        d_model=cfg["d_model"], depth=cfg["depth"], n_heads=cfg["n_heads"],
        recent_len=cfg["recent_len"], drop=0.0, smooth_step_pos=False,
    ).eval()
    mq.load_state_dict(deq, strict=True)
    rng = np.random.default_rng(2028)
    L = cfg["ctx_len"]
    x44 = (80.0 + rng.normal(0, 5.0, (N_HAM44_CH, L))).astype(np.float32)
    x44[0, L // 2] = 195.0  # inject arterial flush spike to verify causal despiker parity!
    x44[1] = 122.0 + rng.normal(0, 6.0, L).astype(np.float32)
    x44[2] = 62.0 + rng.normal(0, 4.0, L).astype(np.float32)
    x44[3] = 74.0 + rng.normal(0, 4.0, L).astype(np.float32)
    x44[22] = rng.normal(0.02, 0.06, L).astype(np.float32)
    x44[24:44] = np.nan
    # Exercise active anesthesia / vasopressor / ventilator / perfusion-index causal tracks!
    x44[25] = np.linspace(0.0, 3.8, L, dtype=np.float32)   # Propofol Ct ramp
    x44[27] = np.linspace(0.0, 4.2, L, dtype=np.float32)   # Remifentanil Ct ramp
    x44[29] = np.linspace(0.0, 2.2, L, dtype=np.float32)   # Insp agent
    x44[30] = np.linspace(0.0, 1.4, L, dtype=np.float32)   # Exp agent
    x44[31] = np.linspace(0.0, 8.0, L, dtype=np.float32)   # Vasopressor ramp
    x44[36] = 5.0 + (np.arange(L) > L // 2).astype(np.float32) * 3.0  # PEEP step
    x44[37] = 18.0 + (np.arange(L) > L // 2).astype(np.float32) * 4.0 # PIP step
    x44[42] = np.linspace(4.5, 1.8, L, dtype=np.float32)   # Perfusion index drop
    x44[7, : L // 2] = np.nan
    mv6 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    a8 = np.array([80.0, 74.0, 0.02, 92.0, 34.0, 188.0, 122.0, 62.0], dtype=np.float32)
    mc = np.array([0.0], dtype=np.float32)
    dt = np.array([0.0], dtype=np.float32)
    with torch.no_grad():
        oq = mq.forward_onnx_tensors(
            torch.from_numpy(x44)[None], torch.from_numpy(mv6)[None],
            torch.from_numpy(a8)[None], torch.from_numpy(mc), torch.from_numpy(dt),
        )
        of = model.forward_onnx_tensors(
            torch.from_numpy(x44)[None], torch.from_numpy(mv6)[None],
            torch.from_numpy(a8)[None], torch.from_numpy(mc), torch.from_numpy(dt),
        )
    q50_curve = oq[0][0, :, 10].numpy()
    if q50_curve.shape[0] >= 3:
        gl = np.abs(q50_curve[1:-1] - 0.5 * (q50_curve[:-2] + q50_curve[2:]))
        max_glitch_mmhg = float(gl.max())
        max_glitch_idx = int(np.argmax(gl) + 1)
    else:
        max_glitch_mmhg, max_glitch_idx = 0.0, 0

    if enforce_no_sinkhole and (max_glitch_mmhg > 1.5 or max_sp_jump_ratio > 0.75):
        raise RuntimeError(
            f"[NO-SINKHOLE GATE FAILED for {name}] max_step_glitch={max_glitch_mmhg:.3f} mmHg (idx={max_glitch_idx}), "
            f"step_pos_jump_ratio={max_sp_jump_ratio:.3f} (idx={max_sp_jump_idx}). Refusing to export sinkhole model!"
        )

    _write_bin(out_bin, b"SWH3", cfg, specs)
    info: dict[str, Any] = {
        "bin_mb": round(out_bin.stat().st_size / 1e6, 2),
        "magic": "SWH3",
        "cfg": cfg,
        "fp16_vs_fp32_max_abs": round(float((oq[0] - of[0]).abs().max().item()), 5),
        "step_pos_max_jump_ratio": round(max_sp_jump_ratio, 4),
        "step_pos_max_jump_idx": max_sp_jump_idx,
        "max_step_glitch_mmhg": round(max_glitch_mmhg, 4),
        "max_step_glitch_idx": max_glitch_idx,
    }
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        inp = np.concatenate([x44.ravel(), mv6, a8, mc, dt]).astype(np.float32)
        out = np.concatenate([t.numpy().ravel() for t in oq]).astype(np.float32)
        inp.tofile(ref_dir / "ham_v2_in.f32")
        out.tofile(ref_dir / "ham_v2_out.f32")
    return info


def export_ham_wav14l_model(
    model: SwinusHAMWav14LModel,
    name: str,
    out_bin: Path,
    ref_dir: Path | None = None,
    ref_prefix: str = "ham_wav14l",
) -> dict[str, Any]:
    skip = {"ac_lags", "ac_lag_idx", "ac_ch_sqrt_w", "t_hor_grid", "t_hor_grid_f"}
    sd = model.cpu().eval().state_dict()
    specs, deq = _quantize_state_fp16(sd, skip_keys=skip)
    pv = getattr(model, "prior_version", "v2")
    magic = b"SWW3" if pv == "v3" else b"SWW2"
    cfg = {
        "name": name,
        "ctx_n": int(model.ctx_n),
        "hor_n": int(model.hor_n),
        "patch_len": int(model.patch_len),
        "d_model": int(model.enc_blocks[0].ln1.normalized_shape[0]),
        "depth": int(len(model.enc_blocks)),
        "n_heads": int(model.n_heads),
        "prior_version": pv,
    }
    _write_bin(out_bin, magic, cfg, specs)

    info: dict[str, Any] = {"bin_mb": round(out_bin.stat().st_size / 1e6, 2), "magic": magic.decode(), "cfg": cfg}
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        mq = SwinusHAMWav14LModel(
            ctx_n=cfg["ctx_n"], hor_n=cfg["hor_n"], patch_len=cfg["patch_len"],
            d_model=cfg["d_model"], depth=cfg["depth"], n_heads=cfg["n_heads"],
            drop=0.0, prior_version=pv,
        ).eval()
        mq.load_state_dict(deq, strict=True)
        rng = np.random.default_rng(2027)
        ctx_s = cfg["ctx_n"] // 125
        # Periodic synthetic cardiac waveform (RR=96.4 samples = 77.8 bpm) + baseline drift so v3 sub-sample lock shines!
        t_idx = np.arange(cfg["ctx_n"], dtype=np.float32)
        base_beat = np.sin(2.0 * np.pi * t_idx / 96.4) + 0.5 * np.cos(4.0 * np.pi * t_idx / 96.4) + 0.15 * np.sin(2.0 * np.pi * t_idx / 500.0)
        cw = (0.7 * base_beat[None, :] + rng.normal(0, 0.15, (N_WAV_CH, cfg["ctx_n"]))).astype(np.float32)
        co = np.ones((N_WAV_CH, cfg["ctx_n"]), dtype=np.float32)
        co[6:12, : cfg["ctx_n"] // 2] = 0.0  # exercise right-aligned variable-context & missing leads!
        cw[6:12, : cfg["ctx_n"] // 2] = 0.0
        co[13, :] = 0.0  # exercise cuffless masked ABP channel!
        cw[13, :] = 0.0
        sc = rng.normal(0, 0.5, (7, ctx_s)).astype(np.float32)
        so = np.ones((7, ctx_s), dtype=np.float32)
        mp = np.ones(N_WAV_CH, dtype=np.float32)
        av = np.array([82.0, 122.0, 64.0, 74.0, 1.0], dtype=np.float32)
        with torch.no_grad():
            oq = mq.forward_onnx_tensors(
                torch.from_numpy(cw)[None], torch.from_numpy(co)[None],
                torch.from_numpy(sc)[None], torch.from_numpy(so)[None],
                torch.from_numpy(mp)[None], torch.from_numpy(av)[None],
            )
            of = model.forward_onnx_tensors(
                torch.from_numpy(cw)[None], torch.from_numpy(co)[None],
                torch.from_numpy(sc)[None], torch.from_numpy(so)[None],
                torch.from_numpy(mp)[None], torch.from_numpy(av)[None],
            )
        info["fp16_vs_fp32_max_abs"] = round(float((oq[0] - of[0]).abs().max().item()), 5)
        inp = np.concatenate([cw.ravel(), co.ravel(), sc.ravel(), so.ravel(), mp, av]).astype(np.float32)
        out = np.concatenate([t.numpy().ravel() for t in oq]).astype(np.float32)
        inp.tofile(ref_dir / f"{ref_prefix}_in.f32")
        out.tofile(ref_dir / f"{ref_prefix}_out.f32")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-refs-dir", type=Path, default=None, help="Generate tiny FP16 parity fixtures for cargo test")
    ap.add_argument("--trend-ckpt", type=Path, default=None)
    ap.add_argument("--v2-ckpt", type=Path, default=None)
    ap.add_argument("--wav14l-ckpt", type=Path, default=None)
    ap.add_argument("--allow-sinkhole", action="store_true", help="Bypass automatic No-Sinkhole smoothness gate (diagnostics only)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_refs_dir is not None:
        torch.manual_seed(42)
        mt = SwinusHAMEdgeModel(ctx_len=48, hor_len=24, patch_len=12, d_model=64, depth=2, n_heads=4, recent_len=32, drop=0.0).eval()
        # Non-zero init of zero-init residual heads so parity exercises EVERY weight matrix!
        with torch.no_grad():
            for nm in ("bp_coh_raw", "event_head"):
                getattr(mt, nm).weight.normal_(0.0, 0.05)
                getattr(mt, nm).bias.normal_(0.0, 0.05)
        it = export_ham_trend_model(mt, "ham-trend-smoke", args.smoke_refs_dir / "ham_trend_ref.bin", cuff_interval=15, ref_dir=args.smoke_refs_dir)
        print("SMOKE TREND:", json.dumps(it), flush=True)

        mv2 = SwinusHAMv2Edge(ctx_len=48, hor_len=24, patch_len=12, d_model=64, depth=2, n_heads=4, recent_len=32, drop=0.0).eval()
        with torch.no_grad():
            mv2.hor_dec.bp_coh_step.weight.normal_(0.0, 0.05)
            mv2.hor_dec.bp_coh_step.bias.normal_(0.0, 0.05)
            mv2.event_head.weight.normal_(0.0, 0.05)
            mv2.event_head.bias.normal_(0.0, 0.05)
        iv2 = export_ham_v2_model(mv2, "ham-v2-smoke", args.smoke_refs_dir / "ham_v2_ref.bin", cuff_interval=15, ref_dir=args.smoke_refs_dir)
        print("SMOKE HAM-v2 SWH3:", json.dumps(iv2), flush=True)

        mw = SwinusHAMWav14LModel(ctx_n=1000, hor_n=250, patch_len=25, d_model=64, depth=2, n_heads=4, drop=0.0, prior_version="v2").eval()
        with torch.no_grad():
            mw.ref_out.weight.normal_(0.0, 0.03)
            mw.ref_out.bias.normal_(0.0, 0.03)
            mw.vit_head[-1].weight.normal_(0.0, 0.03)
            mw.vit_head[-1].bias.normal_(0.0, 0.03)
        iw = export_ham_wav14l_model(mw, "ham-wav14l-smoke", args.smoke_refs_dir / "ham_wav14l_ref.bin", ref_dir=args.smoke_refs_dir, ref_prefix="ham_wav14l")
        print("SMOKE WAV14L SWW2:", json.dumps(iw), flush=True)

        mw3 = SwinusHAMWav14LModel(ctx_n=1000, hor_n=250, patch_len=25, d_model=64, depth=2, n_heads=4, drop=0.0, prior_version="v3").eval()
        with torch.no_grad():
            mw3.ref_out.weight.normal_(0.0, 0.03)
            mw3.ref_out.bias.normal_(0.0, 0.03)
            mw3.vit_head[-1].weight.normal_(0.0, 0.03)
            mw3.vit_head[-1].bias.normal_(0.0, 0.03)
        iw3 = export_ham_wav14l_model(mw3, "ham-wav14l-v3-smoke", args.smoke_refs_dir / "ham_wav14l_v3_ref.bin", ref_dir=args.smoke_refs_dir, ref_prefix="ham_wav14l_v3")
        print("SMOKE WAV14L SWW3:", json.dumps(iw3), flush=True)

    if args.trend_ckpt is not None:
        ck = torch.load(args.trend_ckpt, map_location="cpu", weights_only=False)
        c = ck["config"]
        m = SwinusHAMEdgeModel(
            ctx_len=int(c["ctx_len"]), hor_len=int(c["hor_len"]), patch_len=int(c["patch_len"]),
            d_model=int(c["d_model"]), depth=int(c["depth"]), n_heads=int(c["n_heads"]), drop=0.0,
        ).eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        info = export_ham_trend_model(
            m, ck["model_name"], args.out_dir / f"{ck['model_name']}.bin",
            cuff_interval=int(c["cuff_interval_steps"]), ref_dir=args.out_dir / "refs_trend",
        )
        print("EXPORTED TREND:", json.dumps(info), flush=True)

    if args.v2_ckpt is not None:
        ck = torch.load(args.v2_ckpt, map_location="cpu", weights_only=False)
        c = ck["config"]
        m_name = str(c.get("model_name") or ck.get("model_name") or args.v2_ckpt.stem.replace("_best", ""))
        use_smooth = any(k.endswith("hor_dec.step_pos_proj.weight") for k in ck["state_dict"].keys())
        m = SwinusHAMv2Edge(
            ctx_len=int(c["ctx_len"]), hor_len=int(c["hor_len"]), patch_len=int(c["patch_len"]),
            d_model=int(c["d_model"]), depth=int(c["depth"]), n_heads=int(c["n_heads"]),
            drop=0.0, smooth_step_pos=use_smooth,
        ).eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        info = export_ham_v2_model(
            m, m_name, args.out_dir / f"{m_name}.bin",
            cuff_interval=int(c["cuff_interval_steps"]), ref_dir=args.out_dir / "refs_v2",
            enforce_no_sinkhole=(not args.allow_sinkhole),
        )
        print("EXPORTED HAM-V2:", json.dumps(info), flush=True)

    if args.wav14l_ckpt is not None:
        ck = torch.load(args.wav14l_ckpt, map_location="cpu", weights_only=False)
        c = ck["config"]
        m = SwinusHAMWav14LModel(
            d_model=int(c["d_model"]), depth=int(c["depth"]), n_heads=int(c["n_heads"]), drop=0.0,
            prior_version=str(c.get("prior_version", "v2")),
        ).eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        info = export_ham_wav14l_model(
            m, ck["model_name"], args.out_dir / f"{ck['model_name']}.bin",
            ref_dir=args.out_dir / "refs_wav14l",
        )
        print("EXPORTED WAV14L:", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
