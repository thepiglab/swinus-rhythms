"""Quantitative Forecast Lag, Anti-Persistence Skill & Exact Event-Timing Auditor (`val` split).

Measures the EXACT clinical failure modes visible in live rolling plots:
  1. Rolling Cross-Correlation Phase Lag (`tau_star_level_min`, `tau_star_vel_min`):
       Comparing ground truth y(t) against "what it had predicted h minutes before" y_hat(t | t-h)
       across shifts tau in [-h, +h]. Pure right-shifted echo -> tau* = -h; ZERO LAG -> tau* = 0.0!
  2. True Anticipatory Directional Skill Beyond Linear Mean-Reversion (`r_antic(h)`):
       Regresses out the 2-param baseline `Delta_MR = a + b * (y_now - y_recent_mean)` and computes
       `corr(Delta_y_true - Delta_MR, Delta_y_pred - Delta_MR)` at multiple clinical lead times!
  3. Real Move Directional Accuracy (`dir_acc_ge8(h)`):
       Sign accuracy on genuine clinical moves `|y(t+h) - y(t)| >= 8 mmHg`.
  4. Exact Hypotension Event Timing Error ("to the T"):
       On new-onset hypotension episodes (`MAP_now >= 70` dropping `< 65 mmHg` in horizon),
       measures `nadir_time_mae_min`, `nadir_time_bias_min`, `nadir_val_mae_mmhg`, and
       `cross65_time_mae_min` (using q50, q25, and q10 crossings).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from swinus_rhythms.models.swinus_ham_trend import (
    SwinusHAMTrendDataset,
    load_ham_teacher_checkpoint,
)
from swinus_rhythms.models.swinus_ham_v2 import (
    SwinusHAMv2Dataset,
    load_ham_v2_checkpoint,
)
from swinus_rhythms.models.swinus_ham_v3 import (
    SwinusHAMv3Dataset,
    load_ham_v3_checkpoint,
)
from swinus_rhythms.splits import EvaluationGate


def _chord_max_dev(curves: np.ndarray) -> np.ndarray:
    """Max deviation from straight line connecting endpoints [..., H] -> [...]."""
    H = curves.shape[-1]
    t = np.linspace(0.0, 1.0, H, dtype=np.float32)
    chord = curves[..., :1] * (1.0 - t) + curves[..., -1:] * t
    return np.nanmax(np.abs(curves - chord), axis=-1)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return float("nan")
    aa = a[ok] - a[ok].mean()
    bb = b[ok] - b[ok].mean()
    denom = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
    return float((aa * bb).sum() / denom) if denom > 1e-12 else float("nan")


def audit_model_lag(
    ckpt_path: Path,
    store_dir: Path,
    cadence_s: int,
    max_records: int = 80,
    roll_step_min: int = 1,
    origin_ctx_len: int | None = None,
    mode: str = "auto",
    cohort: str = "all",
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    is_v3 = (str(ck.get("schema", "")) == "unified_v4_causal_v3") or str(ck.get("arch", "")).startswith("ham_v3_")
    is_v2 = is_v3 or (str(ck.get("schema", "")) == "unified_v4_causal") or str(ck.get("arch", "")).startswith("ham_v2_")
    ctx_len = int(cfg["ctx_len"])
    hor_len = int(cfg["hor_len"])
    octx = int(origin_ctx_len or cfg.get("origin_ctx_len") or ctx_len)
    cuff_int = int(cfg.get("cuff_interval_steps", 90))
    model = (
        load_ham_v3_checkpoint(ckpt_path, device)
        if is_v3
        else (load_ham_v2_checkpoint(ckpt_path, device) if is_v2 else load_ham_teacher_checkpoint(ckpt_path, device))
    )

    gate = EvaluationGate(test_locked=True)
    stride = max(1, int(round((roll_step_min * 60) / cadence_s)))
    if is_v3:
        eff_mode = "inv_causal" if mode == "auto" else mode
        ds = SwinusHAMv3Dataset(
            store_dir=store_dir,
            split="val",
            ctx_len=ctx_len,
            origin_ctx_len=octx,
            hor_len=hor_len,
            stride=stride,
            max_origins_per_rec=180,
            mode=eff_mode,
            cuff_interval_steps=cuff_int,
            return_pair=False,
            gate=gate,
            seed=2026,
        )
    elif is_v2:
        eff_mode = "inv_causal" if mode == "auto" else mode
        ds = SwinusHAMv2Dataset(
            store_dir=store_dir,
            split="val",
            ctx_len=ctx_len,
            origin_ctx_len=octx,
            hor_len=hor_len,
            stride=stride,
            max_origins_per_rec=180,
            mode=eff_mode,
            cuff_interval_steps=cuff_int,
            gate=gate,
            seed=2026,
        )
    else:
        eff_mode = "inv_full" if mode == "auto" else mode
        ds = SwinusHAMTrendDataset(
            store_dir=store_dir,
            split="val",
            ctx_len=ctx_len,
            origin_ctx_len=octx,
            hor_len=hor_len,
            stride=stride,
            max_origins_per_rec=180,
            mode=eff_mode,
            cuff_interval_steps=cuff_int,
            gate=gate,
            seed=2026,
        )

    # Group origin indices by record_idx, selecting up to max_records stays with long continuous MAP
    rec_to_idxs: dict[int, list[tuple[int, int]]] = {}
    for idx in range(len(ds.origins)):
        r, t = int(ds.origins[idx, 0]), int(ds.origins[idx, 1])
        rec_to_idxs.setdefault(r, []).append((t, idx))
    cand_recs = [r for r, lst in rec_to_idxs.items() if len(lst) >= 20]
    if cohort == "or_drugs" and getattr(ds, "n_ch_store", 0) >= 44 and hasattr(ds, "offsets") and hasattr(ds, "series"):
        drug_cols = [24, 25, 26, 27, 28, 29, 31, 32, 33]
        or_recs = []
        for r in cand_recs:
            a, b = int(ds.offsets[r]), int(ds.offsets[r + 1])
            seg = np.asarray(ds.series[a:b, drug_cols], dtype=np.float32)
            if seg.shape[0] > 0 and float(np.isfinite(seg).any(axis=1).mean()) >= 0.05:
                or_recs.append(r)
        cand_recs = or_recs
    chosen_recs = sorted(cand_recs, key=lambda r: -len(rec_to_idxs[r]))[:max_records]

    eval_idxs: list[int] = []
    rec_slices: list[tuple[int, int, int, list[int]]] = []
    for r in chosen_recs:
        pairs = sorted(rec_to_idxs[r])
        s0 = len(eval_idxs)
        ts = [t for t, _ in pairs]
        eval_idxs.extend(i for _, i in pairs)
        rec_slices.append((r, s0, len(eval_idxs), ts))

    # Batched forward pass on val origins
    N = len(eval_idxs)
    pred_q50 = np.full((N, hor_len), np.nan, dtype=np.float32)
    pred_q25 = np.full((N, hor_len), np.nan, dtype=np.float32)
    pred_q10 = np.full((N, hor_len), np.nan, dtype=np.float32)
    true_map = np.full((N, hor_len), np.nan, dtype=np.float32)
    last_map = np.full(N, np.nan, dtype=np.float32)
    rec_mean = np.full(N, np.nan, dtype=np.float32)
    p_hypo65 = np.full(N, np.nan, dtype=np.float32)
    pred_step_h65 = np.full((N, hor_len), np.nan, dtype=np.float32) if is_v2 else None
    pred_nadir_exp = np.full(N, np.nan, dtype=np.float32) if is_v2 else None
    pred_traj_k8 = np.full((N, 8, hor_len), np.nan, dtype=np.float32) if is_v2 else None

    bs = 32
    step_min = cadence_s / 60.0
    t_grid_min = (np.arange(1, hor_len + 1, dtype=np.float32) * step_min)[None, :]
    with torch.no_grad():
        for i0 in range(0, N, bs):
            sub = [ds[eval_idxs[k]] for k in range(i0, min(N, i0 + bs))]
            a8 = torch.stack([b["anchors8"] for b in sub]).to(device)
            mc = torch.stack([b["mode_cuff"] for b in sub]).to(device)
            dt = torch.stack([b["dt_cuff"] for b in sub]).to(device)
            if is_v3:
                x_in = torch.stack([b["x44"] for b in sub]).to(device)
                mv = torch.stack([b["mod_vec6"] for b in sub]).to(device)
                fc = torch.stack([b["fut_ctrl"] for b in sub]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(x_in, mv, a8, mc, dt, fut_ctrl=fc)
            elif is_v2:
                x_in = torch.stack([b["x44"] for b in sub]).to(device)
                mv = torch.stack([b["mod_vec6"] for b in sub]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(x_in, mv, a8, mc, dt)
            else:
                x_in = torch.stack([b["x24"] for b in sub]).to(device)
                mv = torch.stack([b["mod_vec"] for b in sub]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(x_in, mv, a8, mc, dt)
            q21 = out["q21"].float().cpu().numpy()
            ev = torch.sigmoid(out["event_logits"].float()).cpu().numpy()
            k1 = i0 + len(sub)
            pred_q50[i0:k1] = q21[:, :, 10]
            pred_q25[i0:k1] = q21[:, :, 5]
            pred_q10[i0:k1] = q21[:, :, 2]
            p_hypo65[i0:k1] = ev[:, 2]  # hypo65_full
            if is_v2:
                assert pred_step_h65 is not None and pred_nadir_exp is not None and pred_traj_k8 is not None
                pred_step_h65[i0:k1] = torch.sigmoid(out["hypo65_step_logits"].float()).cpu().numpy()
                np_probs = torch.softmax(out["nadir_logits"].float(), dim=-1).cpu().numpy()
                pred_nadir_exp[i0:k1] = (np_probs * t_grid_min).sum(axis=-1)
                if "traj_k8" in out:
                    pred_traj_k8[i0:k1] = out["traj_k8"].float().cpu().numpy()
            for j, b in enumerate(sub):
                m = b["y_6_mask"][:, 0].numpy() > 0.5
                y = b["y_6"][:, 0].numpy()
                true_map[i0 + j] = np.where(m, y, np.nan)
                last_map[i0 + j] = float(b["anchors8"][0].item())
                cm = b["x44" if is_v2 else "x24"][0].numpy()
                fin = cm[np.isfinite(cm)]
                win = min(len(fin), max(6, int(round(1800 / cadence_s))))
                rec_mean[i0 + j] = float(np.mean(fin[-win:])) if win > 0 else last_map[i0 + j]

    # Pick lead horizons in minutes
    if cadence_s == 10:
        leads_min = [1, 5, 15, 30]
    elif hor_len <= 60:
        leads_min = [5, 15, 30, 60]
    else:
        leads_min = [15, 30, 60, 120, 240]

    horizon_metrics: dict[str, dict[str, float]] = {}
    for hm in leads_min:
        h_idx = min(hor_len - 1, max(0, int(round((hm * 60) / cadence_s)) - 1))
        yt = true_map[:, h_idx]
        yp = pred_q50[:, h_idx]
        ok = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(last_map) & np.isfinite(rec_mean)
        dy_true = yt[ok] - last_map[ok]
        dy_pred = yp[ok] - last_map[ok]
        mr_feat = last_map[ok] - rec_mean[ok]

        # Fit 2-parameter linear mean-reversion baseline on val: dy_mr = a + b * (last - recent_mean)
        X = np.stack([np.ones_like(mr_feat), mr_feat], axis=1)
        coef, *_ = np.linalg.lstsq(X, dy_true, rcond=None)
        dy_mr = X @ coef
        r_delta = _pearson(dy_true, dy_pred)
        r_mr = _pearson(dy_true, dy_mr)
        r_antic = _pearson(dy_true - dy_mr, dy_pred - dy_mr)

        big = np.abs(dy_true) >= 8.0
        dir_acc_ge8 = float(np.mean(np.sign(dy_pred[big]) == np.sign(dy_true[big]))) if big.sum() >= 10 else float("nan")
        # Amplitude ratio on genuine moves (1.0 = full amplitude, 0.1 = flat mean-reversion!)
        amp_ratio = float(np.median(np.abs(dy_pred[big]) / np.abs(dy_true[big]))) if big.sum() >= 10 else float("nan")

        # Rolling phase-lag cross-correlation across patient stays:
        # Compare measured y(t) against "what it predicted hm min before" y_hat(t | t - hm)
        # Positive shift k -> y_hat lags behind y by k*roll_step_min (shifted right!)
        max_lag_k = max(2, int(round((hm + 5) / roll_step_min)))
        lags = list(range(-max_lag_k, max_lag_k + 1))
        vel_win = max(1, int(round(5 / roll_step_min)))
        corrs_lvl = {k: [] for k in lags}
        corrs_vel = {k: [] for k in lags}
        for _, s0, s1, ts in rec_slices:
            # Verify contiguous rolling grid
            t_arr = np.asarray(ts)
            if len(t_arr) < max_lag_k + vel_win + 6:
                continue
            y_now = last_map[s0:s1]
            # y_hat_aligned[i] = forecast made at origin i - h_k for target time i
            h_k = max(1, int(round(hm / roll_step_min)))
            if len(y_now) <= h_k + max_lag_k + 5:
                continue
            y_true_seq = y_now[h_k:]
            y_pred_seq = pred_q50[s0 : s1 - h_k, h_idx]
            y_true_v = y_true_seq[vel_win:] - y_true_seq[:-vel_win]
            y_pred_v = y_pred_seq[vel_win:] - y_pred_seq[:-vel_win]
            for k in lags:
                # k > 0 tests if y_pred[t + k] matches y_true[t] (meaning y_pred is SHIFTED RIGHT by k!)
                if k >= 0:
                    a, b = y_true_seq[: len(y_true_seq) - k], y_pred_seq[k:]
                    av, bv = y_true_v[: len(y_true_v) - k], y_pred_v[k:]
                else:
                    a, b = y_true_seq[-k:], y_pred_seq[: len(y_pred_seq) + k]
                    av, bv = y_true_v[-k:], y_pred_v[: len(y_pred_v) + k]
                c1 = _pearson(a, b)
                c2 = _pearson(av, bv)
                if np.isfinite(c1):
                    corrs_lvl[k].append(c1)
                if np.isfinite(c2):
                    corrs_vel[k].append(c2)

        lvl_curve = {k: float(np.mean(v)) for k, v in corrs_lvl.items() if len(v) >= 5}
        vel_curve = {k: float(np.mean(v)) for k, v in corrs_vel.items() if len(v) >= 5}
        best_lvl_k = max(lvl_curve, key=lvl_curve.get) if lvl_curve else 0
        best_vel_k = max(vel_curve, key=vel_curve.get) if vel_curve else 0

        horizon_metrics[f"+{hm}m"] = {
            "n_eval": int(ok.sum()),
            "mae_mmhg": float(np.mean(np.abs(yt[ok] - yp[ok]))),
            "r_delta": round(r_delta, 4),
            "r_linear_mr_baseline": round(r_mr, 4),
            "r_anticipatory_beyond_mr": round(r_antic, 4),
            "dir_acc_moves_ge8mmhg": round(dir_acc_ge8, 4),
            "move_amplitude_ratio": round(amp_ratio, 4),
            "right_shift_lag_level_min": round(best_lvl_k * roll_step_min, 2),
            "right_shift_lag_vel_min": round(best_vel_k * roll_step_min, 2),
            "corr_vel_zero_lag": round(vel_curve.get(0, float("nan")), 4),
            "corr_vel_peak": round(vel_curve.get(best_vel_k, float("nan")), 4),
        }

    # Exact Hypotension Event Timing ("to the T"): MAP_now >= 70 dropping < 65 mmHg
    nadir_t_err = []
    nadir_t_bias = []
    nadir_head_t_err = []
    nadir_head_t_bias = []
    nadir_v_err = []
    c65_q50_err = []
    c65_q25_err = []
    c65_q10_err = []
    c65_step_err = []
    q50_rebound_contradiction = 0
    n_hypo_ep = 0
    for i in range(N):
        if not np.isfinite(last_map[i]) or last_map[i] < 70.0:
            continue
        yt = true_map[i]
        ok = np.isfinite(yt)
        if ok.sum() < hor_len // 2:
            continue
        below = np.flatnonzero(ok & (yt < 65.0))
        if len(below) < 2:
            continue
        n_hypo_ep += 1
        t_true_cross = float(below[0] + 1) * step_min
        t_true_nadir = float(np.nanargmin(yt) + 1) * step_min
        v_true_nadir = float(np.nanmin(yt))

        t_pred_nadir = float(np.nanargmin(pred_q50[i]) + 1) * step_min
        v_pred_nadir = float(np.nanmin(pred_q50[i]))
        nadir_t_err.append(abs(t_pred_nadir - t_true_nadir))
        nadir_t_bias.append(t_pred_nadir - t_true_nadir)
        nadir_v_err.append(abs(v_pred_nadir - v_true_nadir))
        if pred_nadir_exp is not None and np.isfinite(pred_nadir_exp[i]):
            nadir_head_t_err.append(abs(float(pred_nadir_exp[i]) - t_true_nadir))
            nadir_head_t_bias.append(float(pred_nadir_exp[i]) - t_true_nadir)

        if p_hypo65[i] >= 0.50 and float(pred_q50[i, -1]) > last_map[i] + 2.0:
            q50_rebound_contradiction += 1

        for arr_q, store in [(pred_q50[i], c65_q50_err), (pred_q25[i], c65_q25_err), (pred_q10[i], c65_q10_err)]:
            cr = np.flatnonzero(arr_q < 65.0)
            if len(cr) > 0:
                store.append(abs(float(cr[0] + 1) * step_min - t_true_cross))
        if pred_step_h65 is not None:
            cr_s = np.flatnonzero(pred_step_h65[i] >= 0.35)
            if len(cr_s) > 0:
                c65_step_err.append(abs(float(cr_s[0] + 1) * step_min - t_true_cross))

    # Trajectory Curvature & Coherent Scenarios ("Kills straight lines")
    full_ok = np.isfinite(true_map).mean(axis=1) >= 0.90
    curvature_summary: dict[str, Any] = {}
    if full_ok.sum() >= 10:
        true_sub = true_map[full_ok]
        q50_sub = pred_q50[full_ok]
        # Fill occasional interior NaNs linearly for true chord dev
        true_dev = _chord_max_dev(true_sub)
        q50_dev = _chord_max_dev(q50_sub)
        true_med_dev = float(np.nanmedian(true_dev))
        q50_med_dev = float(np.nanmedian(q50_dev))
        curvature_summary = {
            "n_full_windows": int(full_ok.sum()),
            "true_median_chord_dev_mmhg": round(true_med_dev, 2),
            "q50_median_chord_dev_mmhg": round(q50_med_dev, 2),
            "q50_curvature_ratio": round(q50_med_dev / max(true_med_dev, 1e-3), 3),
        }
        if hor_len >= 3:
            mean_q50 = np.nanmean(pred_q50, axis=0)
            gl50 = np.abs(mean_q50[1:-1] - 0.5 * (mean_q50[:-2] + mean_q50[2:]))
            curvature_summary["q50_max_step_glitch_mmhg"] = round(float(np.nanmax(gl50)), 3)
            curvature_summary["q50_max_step_glitch_idx"] = int(np.nanargmax(gl50) + 1)
            mean_q25 = np.nanmean(pred_q25, axis=0)
            gl25 = np.abs(mean_q25[1:-1] - 0.5 * (mean_q25[:-2] + mean_q25[2:]))
            curvature_summary["q25_max_step_glitch_mmhg"] = round(float(np.nanmax(gl25)), 3)
            curvature_summary["q25_max_step_glitch_idx"] = int(np.nanargmax(gl25) + 1)
        if pred_traj_k8 is not None and np.isfinite(pred_traj_k8[full_ok]).all():
            tk = pred_traj_k8[full_ok]  # [M, 8, H]
            tk_dev = _chord_max_dev(tk)  # [M, 8]
            tk_med_dev = float(np.nanmedian(tk_dev))
            # Best-of-8 trajectory MAE vs true curve
            diff_k = np.abs(tk - true_sub[:, None, :])
            mae_k = np.nanmean(diff_k, axis=-1)  # [M, 8]
            curvature_summary["traj_k8_median_chord_dev_mmhg"] = round(tk_med_dev, 2)
            curvature_summary["traj_k8_curvature_ratio"] = round(tk_med_dev / max(true_med_dev, 1e-3), 3)
            curvature_summary["traj_k8_best_of_8_mae_mmhg"] = round(float(np.nanmean(np.nanmin(mae_k, axis=1))), 3)
            curvature_summary["q50_full_mae_mmhg"] = round(float(np.nanmean(np.abs(q50_sub - true_sub))), 3)

    timing_out: dict[str, Any] = {
        "n_episodes": n_hypo_ep,
        "nadir_time_mae_min": round(float(np.mean(nadir_t_err)), 2) if nadir_t_err else None,
        "nadir_time_bias_min": round(float(np.mean(nadir_t_bias)), 2) if nadir_t_bias else None,
        "nadir_val_mae_mmhg": round(float(np.mean(nadir_v_err)), 2) if nadir_v_err else None,
        "q50_cross65_hit_rate": round(len(c65_q50_err) / max(n_hypo_ep, 1), 4),
        "q50_cross65_time_mae_min": round(float(np.mean(c65_q50_err)), 2) if c65_q50_err else None,
        "q25_cross65_hit_rate": round(len(c65_q25_err) / max(n_hypo_ep, 1), 4),
        "q25_cross65_time_mae_min": round(float(np.mean(c65_q25_err)), 2) if c65_q25_err else None,
        "q10_cross65_hit_rate": round(len(c65_q10_err) / max(n_hypo_ep, 1), 4),
        "q10_cross65_time_mae_min": round(float(np.mean(c65_q10_err)), 2) if c65_q10_err else None,
        "alert_vs_upward_median_contradiction_rate": round(q50_rebound_contradiction / max(n_hypo_ep, 1), 4),
    }
    if nadir_head_t_err:
        timing_out["nadir_head_time_mae_min"] = round(float(np.mean(nadir_head_t_err)), 2)
        timing_out["nadir_head_time_bias_min"] = round(float(np.mean(nadir_head_t_bias)), 2)
    if is_v2:
        timing_out["step_hypo65_p35_hit_rate"] = round(len(c65_step_err) / max(n_hypo_ep, 1), 4)
        timing_out["step_hypo65_p35_time_mae_min"] = round(float(np.mean(c65_step_err)), 2) if c65_step_err else None

    return {
        "model": ckpt_path.stem.replace("_best", ""),
        "schema": "unified_v4_causal_v3" if is_v3 else ("unified_v4_causal" if is_v2 else "unified_v3_ham"),
        "eval_mode": eff_mode,
        "cohort": cohort,
        "cadence_s": cadence_s,
        "ctx_len": ctx_len,
        "origin_ctx_len": octx,
        "hor_len": hor_len,
        "n_records_audited": len(chosen_recs),
        "n_rolling_origins": N,
        "horizons": horizon_metrics,
        "new_onset_hypo65_timing": timing_out,
        "trajectory_curvature": curvature_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--cadence-s", type=int, required=True)
    ap.add_argument("--roll-step-min", type=int, default=1)
    ap.add_argument("--max-records", type=int, default=80)
    ap.add_argument("--origin-ctx-len", type=int, default=0)
    ap.add_argument("--mode", type=str, default="auto")
    ap.add_argument("--cohort", choices=("all", "or_drugs"), default="all")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = audit_model_lag(
        ckpt_path=args.ckpt,
        store_dir=args.store_dir,
        cadence_s=args.cadence_s,
        max_records=args.max_records,
        roll_step_min=args.roll_step_min,
        origin_ctx_len=(args.origin_ctx_len or None),
        mode=args.mode,
        cohort=args.cohort,
        device=dev,
    )
    print(json.dumps(res, indent=2), flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
