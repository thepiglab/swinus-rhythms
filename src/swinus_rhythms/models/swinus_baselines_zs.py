"""Wave 1 (`val`-only): Classical baselines + Zero-Shot Western TSFM Shootout for `swinus-*`.

Strictly enforces `EvaluationGate(test_locked=True)` (only `val` allowed until final locked lock-release!).
Evaluates across BOTH clinical deployment modes:
  - `invasive`      : Continuous arterial line MAP/SBP/DBP + full vitals
  - `cuff_anchored` : Sparse intermittent q15m NIBP cuff + continuous HR/SpO2/PR/RESP/PPG_amp

All foundation models load 100% OFFLINE from `$HF_HUB_CACHE`
(with `HF_HUB_OFFLINE=1`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from swinus_rhythms.baselines import (
    ewma_forecast,
    persistence_forecast,
    robust_damped_trend_forecast,
    static_current_map_risk,
)
from swinus_rhythms.data.datasets import SwinusForecastDataset
from swinus_rhythms.metrics import (
    auroc_auprc,
    forecast_metrics,
    patient_cluster_bootstrap,
)
from swinus_rhythms.splits import EvaluationGate

Q7_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def _hypo_probs_from_q7(y_q: np.ndarray, thr: float, h_end: int) -> np.ndarray:
    """Compute probability `P(min_{t < h_end} MAP_t < thr)` cleanly from 7 predictive quantiles."""
    # Minimum across horizon of each quantile gives an ordered lower-envelope distribution
    q_min = np.min(y_q[:, :h_end, :], axis=1)  # [N, 7]
    qs = np.asarray(Q7_LEVELS, dtype=np.float64)
    probs = np.zeros(len(y_q), dtype=np.float32)
    for i in range(len(y_q)):
        row = q_min[i]
        if thr <= row[0]:
            probs[i] = 0.025
        elif thr >= row[-1]:
            probs[i] = 0.975
        else:
            probs[i] = float(np.interp(thr, row, qs))
    return probs


def evaluate_predictions_full(
    y_true: np.ndarray,      # [N, H] with NaN for missing
    y_q7: np.ndarray,        # [N, H, 7]
    last_map: np.ndarray,    # [N]
    hypo_y: np.ndarray,      # [N, 6]
    hypo_mask: np.ndarray,   # [N, 6]
    pids: np.ndarray,        # [N]
    hor_len: int,
    hypo_probs_override: np.ndarray | None = None,  # [N, 6] optional learned head
) -> dict[str, Any]:
    """Unified clinical + probabilistic evaluation suite for all `swinus-*` forecasters."""
    # Flatten valid steps for global probabilistic + point metrics
    ok = np.isfinite(y_true)
    y_flat = y_true[ok]
    q_flat = y_q7[ok]
    anc_flat = np.broadcast_to(last_map[:, None], y_true.shape)[ok]
    m_all = forecast_metrics(y_flat, q_flat, Q7_LEVELS, y_anchor=anc_flat, transition_delta=10.0)

    # Persistence baseline on exact same valid points
    pers_mae = float(np.mean(np.abs(anc_flat - y_flat)))
    pers_rmse = float(np.sqrt(np.mean((anc_flat - y_flat) ** 2)))
    skill_mae = float(1.0 - m_all["mae"] / max(pers_mae, 1e-6))

    # Per-horizon sub-buckets (early 1/3, mid 1/3, late 1/3)
    h1, h2 = hor_len // 3, (2 * hor_len) // 3
    sub_maes = {}
    for name, a, b in [("early", 0, h1), ("mid", h1, h2), ("late", h2, hor_len)]:
        s_ok = np.isfinite(y_true[:, a:b])
        if np.any(s_ok):
            sub_maes[f"mae_{name}"] = float(np.mean(np.abs(y_q7[:, a:b, 3][s_ok] - y_true[:, a:b][s_ok])))

    # Forward Hypotension Warning (<65 & <60 mmHg) vs Static Current-MAP Risk + New-Onset!
    h_s, h_m = min(30, hor_len), min(90, hor_len)
    hypo_out: dict[str, Any] = {}
    static_score = static_current_map_risk(last_map)
    for ti, thr in enumerate((65.0, 60.0)):
        for hi, (h_tag, h_end) in enumerate([("short", h_s), ("mid", h_m), ("full", hor_len)]):
            k = ti * 3 + hi
            valid = hypo_mask[:, k] > 0.5
            if int(valid.sum()) < 30:
                continue
            yt = hypo_y[valid, k].astype(int)
            if yt.sum() < 5 or yt.sum() == len(yt):
                continue
            p_q = _hypo_probs_from_q7(y_q7[valid], thr, h_end)
            p_use = hypo_probs_override[valid, k] if hypo_probs_override is not None else p_q
            auroc, auprc = auroc_auprc(yt, p_use)
            st_auroc, st_auprc = auroc_auprc(yt, static_score[valid])
            key = f"hypo{int(thr)}_{h_tag}"
            hypo_out[key] = {
                "auroc": round(auroc, 4),
                "auprc": round(auprc, 4),
                "static_map_auroc": round(st_auroc, 4),
                "static_map_auprc": round(st_auprc, 4),
                "delta_auprc_vs_static": round(auprc - st_auprc, 4),
                "pos_rate": round(float(yt.mean()), 4),
            }
            # New-Onset Hypotension (STRICT clinical utility: current MAP >= thr + 5 mmHg!)
            onset_mask = valid & (last_map >= thr + 5.0)
            if int(onset_mask.sum()) >= 30:
                yo = hypo_y[onset_mask, k].astype(int)
                if yo.sum() >= 5 and yo.sum() < len(yo):
                    po = hypo_probs_override[onset_mask, k] if hypo_probs_override is not None else _hypo_probs_from_q7(y_q7[onset_mask], thr, h_end)
                    o_roc, o_prc = auroc_auprc(yo, po)
                    so_roc, so_prc = auroc_auprc(yo, static_score[onset_mask])
                    hypo_out[f"onset_{key}"] = {
                        "auroc": round(o_roc, 4),
                        "auprc": round(o_prc, 4),
                        "static_map_auroc": round(so_roc, 4),
                        "delta_auroc_vs_static": round(o_roc - so_roc, 4),
                        "n_pos": int(yo.sum()),
                        "n_tot": int(len(yo)),
                    }

    # Patient-clustered bootstrap CI on window-level MAE
    win_mae = np.array([
        float(np.mean(np.abs(y_q7[i, ok[i], 3] - y_true[i, ok[i]]))) if np.any(ok[i]) else np.nan
        for i in range(len(y_true))
    ], dtype=np.float64)
    w_ok = np.isfinite(win_mae)
    boot = patient_cluster_bootstrap(
        pids[w_ok], lambda idx: float(np.mean(win_mae[w_ok][idx])), n_boot=500
    )

    return {
        "n_windows": int(len(y_true)),
        "n_patients": int(len(np.unique(pids))),
        "mae": round(m_all["mae"], 4),
        "rmse": round(m_all["rmse"], 4),
        "median_ae": round(m_all["p50_ae"], 4),
        "p95_ae": round(m_all["p95_ae"], 4),
        "crps": round(m_all["crps"], 4),
        "cov90": round(m_all.get("cov90", float("nan")), 4),
        "cov50": round(m_all.get("cov50", float("nan")), 4),
        "transition_mae": round(m_all.get("transition_mae", float("nan")), 4),
        "pers_mae": round(pers_mae, 4),
        "pers_rmse": round(pers_rmse, 4),
        "skill_mae_vs_pers": round(skill_mae, 4),
        "sub_horizons": sub_maes,
        "hypotension": hypo_out,
        "mae_boot_ci95": [round(boot["ci95_lo"], 4), round(boot["ci95_hi"], 4)],
    }


def _point_to_gaussian_q7(y_hat: np.ndarray, sigma_by_h: np.ndarray) -> np.ndarray:
    """Attach calibrated empirical residual Gaussian quantiles to point baselines."""
    z = np.asarray([-1.6449, -1.2816, -0.6745, 0.0, 0.6745, 1.2816, 1.6449], dtype=np.float32)
    return y_hat[:, :, None] + sigma_by_h[None, :, None] * z[None, None, :]


def run_classical_baselines(ds: SwinusForecastDataset) -> dict[str, Any]:
    """Run Persistence, Causal EWMA, and Robust Theil-Sen Damped Trend on `ds`."""
    N, H = len(ds), ds.hor_len
    y_true = np.full((N, H), np.nan, dtype=np.float32)
    last_map = np.zeros(N, dtype=np.float32)
    hypo_y = np.zeros((N, 6), dtype=np.float32)
    hypo_m = np.zeros((N, 6), dtype=np.float32)
    pids = np.zeros(N, dtype=np.int64)

    p_pers = np.zeros((N, H), dtype=np.float32)
    p_ewma = np.zeros((N, H), dtype=np.float32)
    p_tsen = np.zeros((N, H), dtype=np.float32)

    for i in range(N):
        item = ds[i]
        mctx = item["map_ctx"].numpy()
        ym = item["y_mask"].numpy() > 0.5
        yt = item["y"].numpy()
        y_true[i] = np.where(ym, yt, np.nan)
        last_map[i] = float(item["last_map"].item())
        hypo_y[i] = item["hypo_y"].numpy()
        hypo_m[i] = item["hypo_mask"].numpy()
        pids[i] = int(item["pid"].item())

        p_pers[i] = persistence_forecast(mctx, H)
        if not np.all(np.isfinite(p_pers[i])):
            p_pers[i] = last_map[i]
        p_ewma[i] = ewma_forecast(mctx, H, halflife=6.0)
        if not np.all(np.isfinite(p_ewma[i])):
            p_ewma[i] = last_map[i]
        p_tsen[i] = robust_damped_trend_forecast(mctx, H, window=min(30, len(mctx)), damping=0.92)
        if not np.all(np.isfinite(p_tsen[i])):
            p_tsen[i] = last_map[i]

    # Horizon-wise empirical residual scale from persistence (strictly isotropic, same across models)
    sig_h = np.nanstd(y_true - p_pers, axis=0).astype(np.float32)
    sig_h = np.where(np.isfinite(sig_h) & (sig_h > 1.0), sig_h, 6.0)

    out = {}
    for name, pred in [
        ("swinus-base-persistence", p_pers),
        ("swinus-base-ewma", p_ewma),
        ("swinus-base-theilsen", p_tsen),
    ]:
        q7 = _point_to_gaussian_q7(pred, sig_h)
        out[name] = evaluate_predictions_full(y_true, q7, last_map, hypo_y, hypo_m, pids, H)
        print(
            f"  [{name:28s}] MAE={out[name]['mae']:.3f} CRPS={out[name]['crps']:.3f} "
            f"Trans={out[name]['transition_mae']:.3f} Skill={out[name]['skill_mae_vs_pers']:+.4f}",
            flush=True,
        )
    return out


@torch.no_grad()
def run_chronos3_zs(
    ds: SwinusForecastDataset,
    hf_repo: str,
    model_name: str,
    batch_size: int,
    device: torch.device,
    multivar: bool = True,
) -> dict[str, Any]:
    """Zero-shot Amazon Chronos-3 numerical-only evaluation (`HF_HUB_OFFLINE=1`, ZERO Qwen!)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from chronos import Chronos3Pipeline

    t0 = time.monotonic()
    pipe = Chronos3Pipeline.from_pretrained(hf_repo, local_files_only=True)
    model = pipe.model.to(device).eval()
    q_src = np.asarray(model.chronos_config.quantiles, dtype=np.float64)
    idx_q7 = torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q7_LEVELS], device=device, dtype=torch.long)
    out_patch = int(model.chronos_config.output_patch_size)
    n_patches = math.ceil(ds.hor_len / out_patch)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    all_q7, ys, lms, hys, hms, pids = [], [], [], [], [], []
    for batch in loader:
        mctx = batch["map_ctx"].to(device, dtype=torch.float32)
        B, L = mctx.shape
        if multivar:
            cov = batch["cov_ctx"].to(device, dtype=torch.float32)
            # Keep compact informative covariates: SBP, DBP, HR, SpO2, PR, RESP, NIBP_MAP, dpdt, ppv, PPG_amp
            sel = [0, 1, 2, 3, 4, 5, 9, 12, 13, 14]
            raw = torch.cat([mctx.unsqueeze(1), cov[:, sel, :]], dim=1)
        else:
            raw = mctx.unsqueeze(1)
        V = raw.shape[1]
        ctx_flat = raw.reshape(B * V, L)
        gids = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(V)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(context=ctx_flat, group_ids=gids, num_output_patches=n_patches)
        qp = out.quantile_preds[:, :, : ds.hor_len].float().view(B, V, -1, ds.hor_len)[:, 0]  # [B, 103, H]
        q7 = qp[:, idx_q7, :].transpose(1, 2)  # [B, H, 7]
        q7, _ = torch.sort(q7, dim=-1)
        all_q7.append(q7.cpu().numpy())
        ym = batch["y_mask"].numpy() > 0.5
        ys.append(np.where(ym, batch["y"].numpy(), np.nan))
        lms.append(batch["last_map"].numpy())
        hys.append(batch["hypo_y"].numpy())
        hms.append(batch["hypo_mask"].numpy())
        pids.append(batch["pid"].numpy())

    res = evaluate_predictions_full(
        np.concatenate(ys),
        np.concatenate(all_q7),
        np.concatenate(lms),
        np.concatenate(hys),
        np.concatenate(hms),
        np.concatenate(pids),
        ds.hor_len,
    )
    res["params_m"] = round(n_p, 2)
    res["hf_repo"] = hf_repo
    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    print(
        f"  [{model_name:28s}] MAE={res['mae']:.3f} CRPS={res['crps']:.3f} "
        f"Trans={res['transition_mae']:.3f} Skill={res['skill_mae_vs_pers']:+.4f} "
        f"Cov90={res['cov90']:.3f} ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


@torch.no_grad()
def run_tirex_zs(
    ds: SwinusForecastDataset,
    hf_repo: str,
    model_name: str,
    third_party_dir: Path,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Zero-shot NX-AI TiRex (35.3M sLSTM xLSTM) evaluation."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    src = str(third_party_dir / "tirex" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import tirex  # type: ignore

    t0 = time.monotonic()
    model = tirex.load_model(hf_repo, backend="torch", device=str(device)).eval()
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    n_patches = math.ceil(ds.hor_len / int(model.config.output_patch_size))

    # Linear interpolation matrix from TiRex 9 quantiles [0.1..0.9] -> Q7 [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    q9 = np.linspace(0.1, 0.9, 9)
    W = np.zeros((9, 7), dtype=np.float32)
    for j, tq in enumerate(Q7_LEVELS):
        if tq <= 0.1:
            slope = (0.1 - tq) / 0.1 * 0.825
            W[0, j] = 1.0 + slope
            W[1, j] = -slope
        elif tq >= 0.9:
            slope = (tq - 0.9) / 0.1 * 0.825
            W[-1, j] = 1.0 + slope
            W[-2, j] = -slope
        else:
            k = max(0, min(7, int(np.searchsorted(q9, tq) - 1)))
            t = (tq - q9[k]) / (q9[k + 1] - q9[k])
            W[k, j] = 1.0 - t
            W[k + 1, j] = t
    Wt = torch.from_numpy(W).to(device)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    all_q7, ys, lms, hys, hms, pids = [], [], [], [], [], []
    for batch in loader:
        mctx = batch["map_ctx"].to(device, dtype=torch.float32)
        q_raw = model._forecast_single_step(mctx, new_patch_count=n_patches, dynamic_padding=True)
        q9_t = q_raw.transpose(1, 2)[:, : ds.hor_len, :].float()
        q9_t, _ = torch.sort(q9_t, dim=-1)
        q7 = torch.matmul(q9_t, Wt)
        q7, _ = torch.sort(q7, dim=-1)
        all_q7.append(q7.cpu().numpy())
        ym = batch["y_mask"].numpy() > 0.5
        ys.append(np.where(ym, batch["y"].numpy(), np.nan))
        lms.append(batch["last_map"].numpy())
        hys.append(batch["hypo_y"].numpy())
        hms.append(batch["hypo_mask"].numpy())
        pids.append(batch["pid"].numpy())

    res = evaluate_predictions_full(
        np.concatenate(ys),
        np.concatenate(all_q7),
        np.concatenate(lms),
        np.concatenate(hys),
        np.concatenate(hms),
        np.concatenate(pids),
        ds.hor_len,
    )
    res["params_m"] = round(n_p, 2)
    res["hf_repo"] = hf_repo
    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    print(
        f"  [{model_name:28s}] MAE={res['mae']:.3f} CRPS={res['crps']:.3f} "
        f"Trans={res['transition_mae']:.3f} Skill={res['skill_mae_vs_pers']:+.4f} "
        f"Cov90={res['cov90']:.3f} ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cadence-tag", type=str, default="10s")
    ap.add_argument("--ctx-len", type=int, default=360)
    ap.add_argument("--hor-len", type=int, default=180)
    ap.add_argument("--stride", type=int, default=90)
    ap.add_argument("--max-origins-per-rec", type=int, default=8)
    ap.add_argument("--cuff-interval-steps", type=int, default=90)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--models", nargs="+", default=["classical", "chronos3_base", "chronos3_large", "tirex"])
    ap.add_argument(
        "--third-party-dir",
        type=Path,
        default=Path(os.environ.get("SWINUS_THIRD_PARTY", "third_party")),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)  # STRICTLY val-only!

    report: dict[str, Any] = {
        "cadence": args.cadence_tag,
        "ctx_len": args.ctx_len,
        "hor_len": args.hor_len,
        "split": "val",
        "test_locked": True,
        "modes": {},
    }

    for mode in ("invasive", "cuff_anchored"):
        print(f"\n=== Wave 1 Shootout ({args.cadence_tag}, split=val, mode={mode}) ===", flush=True)
        ds = SwinusForecastDataset(
            args.store_dir,
            split="val",
            ctx_len=args.ctx_len,
            hor_len=args.hor_len,
            stride=args.stride,
            max_origins_per_rec=args.max_origins_per_rec,
            mode=mode,
            cuff_interval_steps=args.cuff_interval_steps,
            gate=gate,
        )
        print(f"  Loaded val dataset: {len(ds)} fixed origins across {len(ds.subj_to_pid)} patients", flush=True)
        mode_res: dict[str, Any] = {}
        if "classical" in args.models:
            mode_res.update(run_classical_baselines(ds))
        if "chronos3_base" in args.models:
            mode_res["swinus-chronos3-473m-zs"] = run_chronos3_zs(
                ds, "amazon/chronos-3-base", "swinus-chronos3-473m-zs", args.batch_size, device, multivar=True
            )
            mode_res["swinus-chronos3-473m-uni-zs"] = run_chronos3_zs(
                ds, "amazon/chronos-3-base", "swinus-chronos3-473m-uni-zs", args.batch_size * 2, device, multivar=False
            )
        if "chronos3_large" in args.models:
            mode_res["swinus-chronos3-1.5b-zs"] = run_chronos3_zs(
                ds, "amazon/chronos-3-large", "swinus-chronos3-1.5b-zs", max(8, args.batch_size // 2), device, multivar=True
            )
        if "tirex" in args.models and (args.third_party_dir / "tirex").exists():
            try:
                mode_res["swinus-tirex-35m-zs"] = run_tirex_zs(
                    ds, "NX-AI/TiRex", "swinus-tirex-35m-zs", args.third_party_dir, args.batch_size * 2, device
                )
            except Exception as e:
                print(f"  [WARN] swinus-tirex-35m-zs skipped: {e!r}", flush=True)
        report["modes"][mode] = mode_res

    out_path = args.out_dir / f"wave1_shootout_{args.cadence_tag}_val.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[Wave 1] SAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
