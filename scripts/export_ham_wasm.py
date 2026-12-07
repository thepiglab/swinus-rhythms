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
    ap.add_argument("--wav14l-ckpt", type=Path, default=None)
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
