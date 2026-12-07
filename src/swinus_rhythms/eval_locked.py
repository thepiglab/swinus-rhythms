"""Post-hoc Mondrian CQR calibration (fit STRICTLY on `val`) + single-look locked test & 4-hospital zero-shot external suite.

Enforces `EvaluationGate(test_locked=True)` by default: `test` and external splits are NEVER accessed
unless `--unlock-final-single-look` is explicitly passed on the CLI.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from swinus_rhythms.data.datasets import SwinusForecastDataset
from swinus_rhythms.metrics import MondrianCQR, patient_cluster_bootstrap
from swinus_rhythms.models.swinus_baselines_zs import evaluate_predictions_full
from swinus_rhythms.models.swinus_edge import load_teacher_checkpoint
from swinus_rhythms.models.swinus_forecaster import COV_SEL_IDX
from swinus_rhythms.splits import EvaluationGate


@torch.no_grad()
def collect_split_predictions(
    model: torch.nn.Module,
    store_dir: Path,
    split: str,
    ctx_len: int,
    hor_len: int,
    stride: int,
    max_origins_per_rec: int,
    cuff_interval_steps: int,
    mode: str,
    batch_size: int,
    device: torch.device,
    gate: EvaluationGate,
    origin_ctx_len: int | None = None,
    control: str = "real",
) -> dict[str, np.ndarray]:
    ds = SwinusForecastDataset(
        store_dir,
        split=split,
        ctx_len=ctx_len,
        hor_len=hor_len,
        stride=stride,
        max_origins_per_rec=max_origins_per_rec,
        mode=mode,
        cuff_interval_steps=cuff_interval_steps,
        origin_ctx_len=origin_ctx_len,
        gate=gate,
    )
    if len(ds) == 0:
        return {}
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    q7s, ys, lms, hys, hms, hlogs, pids = [], [], [], [], [], [], []
    sbp_e, dbp_e, hr_e = [], [], []
    model.eval()
    for batch in loader:
        mctx = batch["map_ctx"].to(device, non_blocking=True)
        cov = batch["cov_ctx"][:, list(COV_SEL_IDX), :].to(device, non_blocking=True)
        lm = batch["last_map"].to(device, non_blocking=True)
        mc = batch["mode_cuff"].to(device, non_blocking=True)
        dt = batch["dt_cuff"].to(device, non_blocking=True)

        if control == "noise":
            mctx = lm[:, None] + torch.randn_like(mctx) * 8.0
            cov = torch.randn_like(cov) * 8.0
        elif control == "zero":
            mctx = torch.zeros_like(mctx)
            cov = torch.zeros_like(cov)
            lm = torch.zeros_like(lm)
        elif control == "mismatch":
            mctx = torch.roll(mctx, shifts=1, dims=0)
            cov = torch.roll(cov, shifts=1, dims=0)
            lm = torch.roll(lm, shifts=1, dims=0)
        elif control == "shuffled":
            perm = torch.randperm(mctx.shape[1], device=device)
            mctx = mctx[:, perm]
            cov = cov[:, :, perm]
        elif control == "prior_only":
            mctx = lm[:, None].expand_as(mctx).clone()
            cov = torch.full_like(cov, float("nan"))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(mctx, cov, lm, mc, dt, cov_drop_p=0.0)

        q7s.append(out["q7"].float().cpu().numpy())
        hlogs.append(out["hypo_logits"].float().cpu().numpy())
        y_raw = batch["y"].numpy()
        ym = batch["y_mask"].numpy()
        ys.append(np.where(ym > 0.5, y_raw, np.nan))
        lms.append(batch["last_map"].numpy())
        hys.append(batch["hypo_y"].numpy())
        hms.append(batch["hypo_mask"].numpy())
        pids.append(batch["pid"].numpy())

        y_all = batch["y_all"].numpy()
        y_all_m = batch["y_all_mask"].numpy()
        for idx_v, key_m, acc in [(1, "sbp_med", sbp_e), (2, "dbp_med", dbp_e), (3, "hr_med", hr_e)]:
            ok = y_all_m[:, :, idx_v] > 0.5
            if np.any(ok):
                acc.append(np.abs(out[key_m].float().cpu().numpy()[ok] - y_all[:, :, idx_v][ok]))

    return {
        "y_true": np.concatenate(ys, axis=0),
        "q7": np.concatenate(q7s, axis=0),
        "last_map": np.concatenate(lms, axis=0),
        "hypo_y": np.concatenate(hys, axis=0),
        "hypo_mask": np.concatenate(hms, axis=0),
        "hypo_logits": np.concatenate(hlogs, axis=0),
        "pids": np.concatenate(pids, axis=0),
        "sbp_mae": np.array([float(np.mean(np.concatenate(sbp_e))) if sbp_e else float("nan")]),
        "dbp_mae": np.array([float(np.mean(np.concatenate(dbp_e))) if dbp_e else float("nan")]),
        "hr_mae": np.array([float(np.mean(np.concatenate(hr_e))) if hr_e else float("nan")]),
    }


def fit_horizon_mondrian_cqr(
    y_true: np.ndarray,
    q7: np.ndarray,
    last_map: np.ndarray,
    alpha: float = 0.10,
) -> MondrianCQR:
    """Fit regime-stratified Mondrian CQR on patient-disjoint `val` for 90% interval [q05, q95]."""
    H = y_true.shape[1]
    anc_rep = np.repeat(last_map[:, None], H, axis=1)
    cqr = MondrianCQR(alpha=alpha, regime_thresholds=(65.0, 75.0))
    cqr.fit(y_true.reshape(-1), q7[:, :, 0].reshape(-1), q7[:, :, 6].reshape(-1), anc_rep.reshape(-1))
    return cqr


def apply_mondrian_cqr_to_q7(q7: np.ndarray, last_map: np.ndarray, cqr: MondrianCQR) -> np.ndarray:
    """Apply fitted Mondrian CQR adjustment to [q05, q95] while enforcing monotonic ordering."""
    q_cal = q7.copy()
    H = q7.shape[1]
    anc_rep = np.repeat(last_map[:, None], H, axis=1)
    lo, hi = cqr.apply(q7[:, :, 0].reshape(-1), q7[:, :, 6].reshape(-1), anc_rep.reshape(-1))
    q_cal[:, :, 0] = np.minimum(lo.reshape(q7.shape[0], H), q_cal[:, :, 1])
    q_cal[:, :, 6] = np.maximum(hi.reshape(q7.shape[0], H), q_cal[:, :, 5])
    return q_cal


def summarize_with_bootstrap(
    pred: dict[str, np.ndarray],
    hor_len: int,
    cqr: MondrianCQR | None = None,
    n_boot: int = 500,
) -> dict[str, Any]:
    if not pred:
        return {"n_windows": 0}
    hypo_probs = 1.0 / (1.0 + np.exp(-np.clip(pred["hypo_logits"], -30.0, 30.0)))
    res = evaluate_predictions_full(
        pred["y_true"], pred["q7"], pred["last_map"], pred["hypo_y"], pred["hypo_mask"],
        pred["pids"], hor_len, hypo_probs_override=hypo_probs,
    )
    res["sbp_mae"] = round(float(pred["sbp_mae"][0]), 4)
    res["dbp_mae"] = round(float(pred["dbp_mae"][0]), 4)
    res["hr_mae"] = round(float(pred["hr_mae"][0]), 4)

    # Patient-clustered bootstrap CI on window-level MAE and CRPS
    y_t, q7, pids = pred["y_true"], pred["q7"], pred["pids"]
    ok = np.isfinite(y_t)
    win_mae = np.nanmean(np.abs(q7[:, :, 3] - y_t), axis=1)
    res["mae_boot95"] = patient_cluster_bootstrap(
        pids.astype(str), lambda ii: float(np.nanmean(win_mae[ii])), n_boot=n_boot
    )
    if cqr is not None:
        q7_cal = apply_mondrian_cqr_to_q7(q7, pred["last_map"], cqr)
        cov90_cal = float(np.mean((y_t[ok] >= q7_cal[:, :, 0][ok]) & (y_t[ok] <= q7_cal[:, :, 6][ok])))
        w90_cal = float(np.mean(q7_cal[:, :, 6][ok] - q7_cal[:, :, 0][ok]))
        res["mondrian_cqr_cov90"] = round(cov90_cal, 4)
        res["mondrian_cqr_width90"] = round(w90_cal, 3)
        res["mondrian_cqr_adjustments"] = {str(k): round(float(v), 4) for k, v in (cqr.q_adjustments or {}).items()}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--splits", type=str, default="val", help="Comma-separated splits (default: val only)")
    ap.add_argument("--val-stride", type=int, default=90)
    ap.add_argument("--max-origins-per-rec", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--run-blind-controls", action="store_true")
    ap.add_argument("--unlock-final-single-look", action="store_true", help="EXPLICITLY unlocks locked test/external splits!")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    ctx_len = int(cfg["ctx_len"])
    hor_len = int(cfg["hor_len"])
    orig_ctx = int(cfg.get("origin_ctx_len", 0)) or None
    cuff_int = int(cfg.get("cuff_interval_steps", 90))
    model = load_teacher_checkpoint(args.ckpt, device)

    gate = EvaluationGate(test_locked=not args.unlock_final_single_look)
    if args.unlock_final_single_look:
        print(f"[eval_locked] WARNING: SINGLE-LOOK TEST/EXTERNAL UNLOCKED at {time.strftime('%Y-%m-%d %H:%M:%S')}!", flush=True)

    # Always fit Mondrian CQR strictly on patient-disjoint `val` (never on test!)
    val_inv = collect_split_predictions(
        model, args.store_dir, "val", ctx_len, hor_len, args.val_stride, args.max_origins_per_rec,
        cuff_int, "invasive", args.batch_size, device, gate, origin_ctx_len=orig_ctx,
    )
    val_cuf = collect_split_predictions(
        model, args.store_dir, "val", ctx_len, hor_len, args.val_stride, args.max_origins_per_rec,
        cuff_int, "cuff_anchored", args.batch_size, device, gate, origin_ctx_len=orig_ctx,
    )
    cqr_inv = fit_horizon_mondrian_cqr(val_inv["y_true"], val_inv["q7"], val_inv["last_map"], alpha=0.10)
    cqr_cuf = fit_horizon_mondrian_cqr(val_cuf["y_true"], val_cuf["q7"], val_cuf["last_map"], alpha=0.10)

    out_report: dict[str, Any] = {
        "model_name": ck.get("model_name", args.ckpt.stem),
        "arch": ck.get("arch", "unknown"),
        "ckpt": str(args.ckpt),
        "test_locked": not args.unlock_final_single_look,
        "splits": {},
    }

    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if sp == "val":
            p_inv, p_cuf = val_inv, val_cuf
        else:
            p_inv = collect_split_predictions(
                model, args.store_dir, sp, ctx_len, hor_len, args.val_stride, args.max_origins_per_rec,
                cuff_int, "invasive", args.batch_size, device, gate, origin_ctx_len=orig_ctx,
            )
            p_cuf = collect_split_predictions(
                model, args.store_dir, sp, ctx_len, hor_len, args.val_stride, args.max_origins_per_rec,
                cuff_int, "cuff_anchored", args.batch_size, device, gate, origin_ctx_len=orig_ctx,
            )
        r_inv = summarize_with_bootstrap(p_inv, hor_len, cqr=cqr_inv, n_boot=args.n_boot)
        r_cuf = summarize_with_bootstrap(p_cuf, hor_len, cqr=cqr_cuf, n_boot=args.n_boot)
        sp_entry: dict[str, Any] = {"invasive": r_inv, "cuff_anchored": r_cuf}
        if "crps" in r_inv and "crps" in r_cuf:
            sp_entry["composite_crps"] = round(0.60 * float(r_inv["crps"]) + 0.40 * float(r_cuf["crps"]), 4)
        if args.run_blind_controls and p_inv:
            ctrls = {}
            for cname in ("noise", "zero", "mismatch", "shuffled", "prior_only"):
                cp = collect_split_predictions(
                    model, args.store_dir, sp, ctx_len, hor_len, args.val_stride, args.max_origins_per_rec,
                    cuff_int, "invasive", args.batch_size, device, gate, origin_ctx_len=orig_ctx, control=cname,
                )
                ctrls[cname] = round(float(np.nanmean(np.abs(cp["q7"][:, :, 3] - cp["y_true"]))), 3)
            sp_entry["signal_blind_controls"] = ctrls
        out_report["splits"][sp] = sp_entry
        print(f"[eval_locked] split={sp} comp_crps={sp_entry.get('composite_crps')} inv_cov90={r_inv.get('cov90')} -> cqr={r_inv.get('mondrian_cqr_cov90')}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_report, indent=2) + "\n")
    print(f"[eval_locked] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
