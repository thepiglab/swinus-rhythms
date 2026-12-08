"""`Swinus Rhythms HAM-Trend` (`swinus-ham-trend-{1.5b,209m,60m-deltanet}` & `swinus-ham-edge-14m`):
Unified Multi-Horizon (`10s / 1m / 4h`) Any-Subset General Cardiac Forecaster.

ONE single model (ZERO ensembles, STRICTLY Western weights, `HF_HUB_OFFLINE=1`) that accepts ANY
available subset of 24 multimodal bedside/wearable channels (`unified_v3_ham`):
  - Hemodynamic:  `MAP, SBP, DBP, NIBP_MAP/SBP/DBP, ABP_dpdt_max, ABP_ppv, CVP`
  - ECG (causal): `ECG_HR, ECG_RMSSD, ECG_SDNN, ECG_RR_IRREG, ECG_R_AMP, ECG_QRS_MS, ECG_ST_MV, ECG_PPG_PTT_MS`
  - Bedside Covs: `HR, SpO2, PR, RESP, EtCO2, Temp, PPG_amp`

And jointly forecasts ALL 6 cardiac target families + 9 CDF-anchored clinical deterioration events:
  1. `MAP` (`21` strictly non-crossing quantiles) + coherent `SBP > MAP > DBP`
  2. `HR` (`7` non-crossing quantiles)
  3. `ECG_ST_MV` (`7` quantiles — acute ischemic ST-segment deviation, mV)
  4. `ECG_QRS_MS` (`7` quantiles — intraventricular conduction widening, ms)
  5. `ECG_RMSSD` (`7` quantiles — beat-to-beat parasympathetic HRV, ms)
  6. `ECG_PPG_PTT_MS` (`7` quantiles — ECG-to-PPG Pulse Transit Time, ms)
  7. `9` CDF-anchored clinical alerts: `Hypo <65/<60 (short/mid/full)`, `Tachy >110`, `Brady <50`, `Acute ST Shift >= 0.10 mV`

Key Foundation-Model Breakthrough:
  In `ham_chronos3_dora` (`1.5B`) & `ham_timestral` (`209M`), ALL 6 core targets occupy slots `0..5`
  of the 16-variate group (`ROLE_TARGET` on all 6!), so the pretrained foundation backbone natively
  cross-attends and generates calibrated quantile forecasts for `MAP, HR, ST, QRS, RMSSD, PTT` in
  ONE single forward pass — then `HAMBoundaryNet` (seeing ALL 24 channels + 5-bit modality presence)
  refines every target and unlocks true Any-Subset deployment (`Full`, `Cuff+ECG`, `ECG-Only Zero-BP`,
  `BP Without ECG`, `Minimal Ward`).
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
    _causal_last_finite,
    _cdf_hypo_prior_logits,
    _fredf_deriv_ps_calib_loss,
    _inject_dora_attn,
    _pinball_q21,
    _use_ema_weights,
)
from swinus_rhythms.models.swinus_jepa import RMSNorm
from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, build_optimizer
from swinus_rhythms.splits import EvaluationGate

# 24-channel unified_v3_ham layout:
#  0:MAP, 1:SBP, 2:DBP, 3:HR, 4:SpO2, 5:PR, 6:RESP, 7:EtCO2, 8:Temp, 9:CVP,
# 10:NIBP_MAP, 11:NIBP_SBP, 12:NIBP_DBP, 13:ABP_dpdt_max, 14:ABP_ppv, 15:PPG_amp,
# 16:ECG_HR, 17:ECG_RMSSD, 18:ECG_SDNN, 19:ECG_RR_IRREG, 20:ECG_R_AMP, 21:ECG_QRS_MS, 22:ECG_ST_MV, 23:ECG_PPG_PTT_MS
N_HAM_CH = 24
# 6 core jointly forecasted targets inside x24:
HAM_TGT_IDX = (0, 3, 22, 21, 17, 23)  # MAP, HR, ECG_ST_MV, ECG_QRS_MS, ECG_RMSSD, ECG_PPG_PTT_MS
HAM_TGT_NAMES = ("MAP", "HR", "ECG_ST_MV", "ECG_QRS_MS", "ECG_RMSSD", "ECG_PPG_PTT_MS")
# 16-variate foundation-backbone ordering: slots 0..5 = ALL 6 targets, slots 6..15 = 10 high-signal covariates!
HAM_FM_IDX = (0, 3, 22, 21, 17, 23, 1, 2, 4, 6, 7, 10, 14, 15, 19, 20)

INVASIVE_BP_COLS = (0, 1, 2, 13, 14)
ALL_BP_COLS = (0, 1, 2, 10, 11, 12, 13, 14)
ALL_ECG_COLS = (16, 17, 18, 19, 20, 21, 22, 23)

# Physiological fallbacks, local scales, and hard bounds for the 6 core targets:
TGT_FALLBACK = (80.0, 76.0, 0.0, 90.0, 30.0, 190.0)
TGT_MIN_SC = (2.0, 2.0, 0.04, 4.0, 4.0, 8.0)
TGT_MAX_SC = (35.0, 35.0, 0.60, 40.0, 80.0, 80.0)
TGT_LO = (20.0, 25.0, -1.50, 40.0, 2.0, 60.0)
TGT_HI = (240.0, 240.0, 1.50, 220.0, 350.0, 450.0)
# Normalization denominators for balanced multi-target pinball loss on [ST, QRS, RMSSD, PTT]:
ECG_LOSS_NORM = (0.08, 10.0, 15.0, 18.0)

EVENT_NAMES = (
    "hypo65_short", "hypo65_mid", "hypo65_full",
    "hypo60_short", "hypo60_mid", "hypo60_full",
    "tachy110_full", "brady50_full", "acute_st_shift_full",
)


def _last_finite_np(x: np.ndarray, fb: float) -> float:
    idx = np.flatnonzero(np.isfinite(x))
    return float(x[idx[-1]]) if len(idx) > 0 else fb


def build_ham_origins(
    series: np.ndarray,
    offsets: np.ndarray,
    ctx_len: int,
    hor_len: int,
    stride: int,
    max_origins_per_rec: int = 24,
    allow_ecg_only_records: bool = False,
    min_valid_frac: float = 0.50,
) -> np.ndarray:
    """Build deterministic `[N, 2]` `(rec_idx, origin_rel_t)` origins.

    For `val` (`allow_ecg_only_records=False`), matches `SwinusForecastDataset` MAP criteria exactly
    for apples-to-apples comparison against Waves 1-11! For `train`, also accepts pure-ECG stays.
    """
    origins: list[tuple[int, int]] = []
    n_recs = len(offsets) - 1
    min_c = int(min_valid_frac * ctx_len)
    min_f = int(min_valid_frac * hor_len)
    for r in range(n_recs):
        a, b = int(offsets[r]), int(offsets[r + 1])
        L = b - a
        if L < ctx_len + hor_len:
            continue
        ok_map = np.isfinite(series[a:b, 0])
        if allow_ecg_only_records and series.shape[1] >= 17:
            ok_ecg = np.isfinite(series[a:b, 16])
            ok_pri = ok_map | ok_ecg
        else:
            ok_pri = ok_map
        if int(ok_pri.sum()) < int(0.4 * (ctx_len + hor_len)):
            continue
        cs = np.concatenate([[0], np.cumsum(ok_pri.astype(np.int32))])
        cands = list(range(ctx_len, L - hor_len + 1, stride))
        valid_cands = []
        for t in cands:
            if not ok_pri[t - 1] and not np.any(ok_pri[max(0, t - 3) : t]):
                continue
            if (cs[t] - cs[t - ctx_len]) >= min_c and (cs[t + hor_len] - cs[t]) >= min_f:
                valid_cands.append(t)
        if not valid_cands:
            continue
        if len(valid_cands) > max_origins_per_rec:
            pick = np.linspace(0, len(valid_cands) - 1, max_origins_per_rec, dtype=np.int64)
            valid_cands = [valid_cands[i] for i in pick]
        for t in valid_cands:
            origins.append((r, int(t)))
    return np.asarray(origins, dtype=np.int64) if origins else np.zeros((0, 2), dtype=np.int64)


class SwinusHAMTrendDataset(Dataset):
    """24-channel `unified_v3_ham` dataset with 5-mode Any-Subset clinical masking & 6-target labels."""

    def __init__(
        self,
        store_dir: Path,
        split: str,
        ctx_len: int,
        hor_len: int,
        stride: int = 30,
        max_origins_per_rec: int = 32,
        mode: str = "any_subset",  # any_subset | inv_full | cuff_ecg | ecg_only | bp_no_ecg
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
        if self.series.shape[1] != N_HAM_CH:
            raise ValueError(f"Expected {N_HAM_CH} channels in {store_dir}, got {self.series.shape[1]}")
        self.offsets = np.load(self.store_dir / f"offsets_{split}.npy")
        self.records: list[dict[str, Any]] = json.loads((self.store_dir / f"records_{split}.json").read_text())

        subj_list = sorted({r["subject_id"] for r in self.records})
        s2p = {s: i for i, s in enumerate(subj_list)}
        self.rec_pids = np.asarray([s2p[r["subject_id"]] for r in self.records], dtype=np.int64)

        allow_ecg = self.is_train
        tag = "tr" if allow_ecg else "ev"
        cache_p = self.store_dir / f"origins_ham_{tag}_{split}_L{self.origin_ctx_len}_H{hor_len}_S{stride}_M{max_origins_per_rec}.npy"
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
        vol_boost: float = 0.5,
        hypo_onset_boost: float = 1.5,
        ecg_pair_boost: float = 0.25,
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
        y_sub = np.asarray(self.series[:, 0])[idx]
        last_m = np.asarray(self.series[:, 0])[np.maximum(self.offsets[rec_ids], abs_starts - 1)]
        ok = np.isfinite(y_sub) & np.isfinite(last_m)[:, None]
        diff = np.where(ok, np.abs(y_sub - last_m[:, None]), 0.0)
        vol = diff.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
        mult = np.ones(N, dtype=np.float64)
        if vol_boost > 0.0:
            mult += float(vol_boost) * np.clip(vol / 8.0, 0.0, 2.5)
        if hypo_onset_boost > 0.0:
            y_min = np.where(ok, y_sub, 1e9).min(axis=1)
            is_o65 = (last_m >= 68.0) & (y_min < 65.0)
            is_o60 = (last_m >= 65.0) & (y_min < 60.0)
            mult += float(hypo_onset_boost) * (is_o65.astype(np.float64) + is_o60.astype(np.float64))
        if ecg_pair_boost > 0.0:
            has_ecg = np.isfinite(np.asarray(self.series[:, 22])[np.maximum(self.offsets[rec_ids], abs_starts - 1)])
            mult += float(ecg_pair_boost) * has_ecg.astype(np.float64)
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
        seg = np.array(self.series[a + start_rel : a + rel_t], dtype=np.float32)
        if seg.shape[0] < self.ctx_len:
            ctx_raw = np.full((self.ctx_len, N_HAM_CH), np.nan, dtype=np.float32)
            ctx_raw[self.ctx_len - seg.shape[0] :] = seg
        else:
            ctx_raw = seg.copy()
        fut_raw = np.array(self.series[a + rel_t : a + rel_t + self.hor_len], dtype=np.float32)

        # Harmonize HR (ch 3) with causal ECG_HR (ch 16) when monitor HR is missing!
        ctx_raw[:, 3] = np.where(np.isfinite(ctx_raw[:, 3]), ctx_raw[:, 3], ctx_raw[:, 16])
        fut_hr = np.where(np.isfinite(fut_raw[:, 3]), fut_raw[:, 3], fut_raw[:, 16])

        # Determine active modality masking mode
        has_raw_map = bool(np.isfinite(ctx_raw[:, 0]).sum() >= 3)
        has_raw_ecg = bool(np.isfinite(ctx_raw[:, 16]).sum() >= 3 or np.isfinite(ctx_raw[:, 22]).sum() >= 3)

        if self.mode == "any_subset" and self.is_train:
            r = float(np.random.rand())
            if not has_raw_map:
                eff_mode = "ecg_only"
            elif r < 0.30:
                eff_mode = "inv_full"
            elif r < 0.62:
                eff_mode = "cuff_ecg"
            elif r < 0.78 and has_raw_ecg:
                eff_mode = "ecg_only"
            elif r < 0.92:
                eff_mode = "bp_no_ecg"
            else:
                eff_mode = "minimal_ward"
        else:
            eff_mode = "inv_full" if self.mode == "any_subset" else self.mode

        dt_cuff = 0.0
        mode_cuff = 0.0
        if eff_mode == "inv_full":
            ctx_use = ctx_raw.copy()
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
            # Drop EtCO2/CVP/Temp/PPG randomly
            for c_drop in (7, 8, 9, 15):
                if float(np.random.rand()) < 0.55:
                    ctx_use[:, c_drop] = np.nan
            if not np.isfinite(anc_map):
                anc_map = 80.0
            mode_cuff = 1.0

        # Train-only random covariate sensor dropout (keeps primary mode intact!)
        if self.is_train and float(np.random.rand()) < 0.25:
            for c_opt in (4, 5, 6, 7, 8, 9, 15):
                if float(np.random.rand()) < 0.25:
                    ctx_use[:, c_opt] = np.nan

        # 5-bit explicit modality presence vector: [has_abp, has_cuff, has_ecg, has_ppg, has_resp_spo2]
        has_abp = 1.0 if (mode_cuff < 0.5 and np.isfinite(ctx_use[:, 0]).sum() >= 3) else 0.0
        has_cuff = 1.0 if (np.isfinite(ctx_use[:, 0]).sum() >= 1 or np.isfinite(ctx_use[:, 10]).sum() >= 1) else 0.0
        has_ecg = 1.0 if (np.isfinite(ctx_use[:, 16]).sum() >= 2 or np.isfinite(ctx_use[:, 22]).sum() >= 2) else 0.0
        has_ppg = 1.0 if np.isfinite(ctx_use[:, 15]).sum() >= 2 else 0.0
        has_rs = 1.0 if (np.isfinite(ctx_use[:, 4]).sum() >= 2 or np.isfinite(ctx_use[:, 6]).sum() >= 2) else 0.0
        mod_vec = np.array([has_abp, has_cuff, has_ecg, has_ppg, has_rs], dtype=np.float32)

        # Causal last anchors for 6 core targets + SBP + DBP -> [8]
        # [MAP, HR, ST_MV, QRS_MS, RMSSD, PTT_MS, SBP, DBP]
        anc_sbp = _last_finite_np(ctx_use[:, 1], anc_map + 35.0)
        anc_dbp = _last_finite_np(ctx_use[:, 2], anc_map - 20.0)
        anc_hr = float(np.clip(_last_finite_np(ctx_use[:, 3], 76.0), 30.0, 220.0))
        anc_st = float(np.clip(_last_finite_np(ctx_use[:, 22], 0.0), -1.0, 1.0))
        anc_qrs = float(np.clip(_last_finite_np(ctx_use[:, 21], 90.0), 50.0, 200.0))
        anc_rmssd = float(np.clip(_last_finite_np(ctx_use[:, 17], 30.0), 4.0, 250.0))
        anc_ptt = float(np.clip(_last_finite_np(ctx_use[:, 23], 190.0), 80.0, 380.0))
        anchors8 = np.array([anc_map, anc_hr, anc_st, anc_qrs, anc_rmssd, anc_ptt, anc_sbp, anc_dbp], dtype=np.float32)

        # Ground-truth future targets:
        # y_6: [H, 6] = [MAP, HR, ST_MV, QRS_MS, RMSSD, PTT_MS]
        # y_bp: [H, 2] = [SBP, DBP]
        y_6 = np.stack([
            fut_raw[:, 0], fut_hr, fut_raw[:, 22], fut_raw[:, 21], fut_raw[:, 17], fut_raw[:, 23],
        ], axis=-1).astype(np.float32)
        y_6_mask = np.isfinite(y_6).astype(np.float32)
        y_6_clean = np.where(np.isfinite(y_6), y_6, 0.0).astype(np.float32)

        y_bp2 = fut_raw[:, 1:3].copy()
        y_bp2_mask = np.isfinite(y_bp2).astype(np.float32)
        y_bp2_clean = np.where(np.isfinite(y_bp2), y_bp2, 0.0).astype(np.float32)

        # 9 clinical event labels & masks
        ev_y = np.zeros(9, dtype=np.float32)
        ev_m = np.zeros(9, dtype=np.float32)
        h_s = min(30, self.hor_len)
        h_m = min(90, self.hor_len)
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

        # Acute ST-segment shift |ST(t) - ST_base| >= 0.10 mV (only when causal ST baseline exists!)
        ok_st = np.isfinite(fut_raw[:, 22])
        has_st_base = bool(np.isfinite(ctx_raw[:, 22]).sum() >= 2)
        if has_st_base and int(ok_st.sum()) >= max(4, self.hor_len // 5):
            st_b_true = _last_finite_np(ctx_raw[:, 22], 0.0)
            ev_m[8] = 1.0
            ev_y[8] = 1.0 if int(np.sum(np.abs(fut_raw[ok_st, 22] - st_b_true) >= 0.10)) >= 2 else 0.0

        return {
            "x24": torch.from_numpy(ctx_use.T.copy()),            # [24, L] (NaN where missing/masked)
            "mod_vec": torch.from_numpy(mod_vec),                 # [5]
            "anchors8": torch.from_numpy(anchors8),               # [8]
            "mode_cuff": torch.tensor(mode_cuff, dtype=torch.float32),
            "dt_cuff": torch.tensor(dt_cuff, dtype=torch.float32),
            "y_6": torch.from_numpy(y_6_clean),                   # [H, 6]
            "y_6_mask": torch.from_numpy(y_6_mask),               # [H, 6]
            "y_bp2": torch.from_numpy(y_bp2_clean),               # [H, 2] (SBP, DBP)
            "y_bp2_mask": torch.from_numpy(y_bp2_mask),           # [H, 2]
            "event_y": torch.from_numpy(ev_y),                    # [9]
            "event_mask": torch.from_numpy(ev_m),                 # [9]
            "pid": torch.tensor(int(self.rec_pids[rec_i]), dtype=torch.long),
        }


def _compute_ham24_anchor_scale(x24: Tensor, anchors8: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Strictly causal per-channel `(anchor24 [B,24], scale24 [B,24], tgt_scales6 [B,6])` (ONNX-clean!)."""
    B, V, L = x24.shape
    dev = x24.device
    # Use recent window for local volatility scale
    x_rec = x24[:, :, -min(180, L):]
    ok = torch.isfinite(x_rec)
    cnt = ok.float().sum(dim=-1).clamp_min(1.0)
    mu_r = torch.where(ok, x_rec, torch.zeros_like(x_rec)).sum(dim=-1) / cnt
    # Anchor the 6 core targets + SBP/DBP to their exact causal last anchors
    anc24 = mu_r.clone()
    anc24[:, 0] = anchors8[:, 0]
    anc24[:, 1] = anchors8[:, 6]
    anc24[:, 2] = anchors8[:, 7]
    anc24[:, 3] = anchors8[:, 1]
    anc24[:, 17] = anchors8[:, 4]
    anc24[:, 21] = anchors8[:, 3]
    anc24[:, 22] = anchors8[:, 2]
    anc24[:, 23] = anchors8[:, 5]

    diff = torch.where(ok, x_rec - anc24.unsqueeze(-1), torch.zeros_like(x_rec))
    sd24 = torch.sqrt((diff * diff).sum(dim=-1) / cnt + 1e-4)
    # Channel-appropriate floor/ceiling so ECG_ST_MV (0.04..0.6 mV) isn't crushed by 1.0 floor!
    lo_vec = torch.full((1, V), 1.0, device=dev, dtype=torch.float32)
    hi_vec = torch.full((1, V), 120.0, device=dev, dtype=torch.float32)
    for k, ci in enumerate(HAM_TGT_IDX):
        lo_vec[0, ci] = TGT_MIN_SC[k]
        hi_vec[0, ci] = TGT_MAX_SC[k]
    lo_vec[0, 19] = 0.02  # ECG_RR_IRREG
    hi_vec[0, 19] = 0.50
    lo_vec[0, 20] = 0.10  # ECG_R_AMP
    hi_vec[0, 20] = 5.0
    sd24 = torch.maximum(torch.minimum(sd24, hi_vec), lo_vec)
    tgt_sc6 = torch.stack([sd24[:, ci] for ci in HAM_TGT_IDX], dim=-1)  # [B, 6]
    return anc24, sd24, tgt_sc6


def _ham_cdf_event_priors(
    map_q21: Tensor,    # [B, H, 21]
    hr_q7: Tensor,      # [B, H, 7]
    st_q7: Tensor,      # [B, H, 7]
    st_base: Tensor,    # [B]
    hor_len: int,
) -> Tensor:
    """9-event detached quantile-CDF prior logits (ONNX opset-17 & pure Rust-WASM safe!)."""
    hypo6 = _cdf_hypo_prior_logits(map_q21, hor_len).float()  # [B, 6]
    hr_f = hr_q7.detach().float()
    p_tachy = torch.max(torch.sigmoid((hr_f - 110.0) / 2.5).mean(dim=-1), dim=1).values.clamp(0.005, 0.995)
    p_brady = torch.max(torch.sigmoid((50.0 - hr_f) / 2.0).mean(dim=-1), dim=1).values.clamp(0.005, 0.995)
    st_f = st_q7.detach().float()
    st_dev = torch.abs(st_f - st_base.detach().float()[:, None, None])
    p_st = torch.max(torch.sigmoid((st_dev - 0.10) / 0.025).mean(dim=-1), dim=1).values.clamp(0.005, 0.995)
    l_tachy = torch.log(p_tachy / (1.0 - p_tachy))
    l_brady = torch.log(p_brady / (1.0 - p_brady))
    l_st = torch.log(p_st / (1.0 - p_st))
    return torch.cat([hypo6, torch.stack([l_tachy, l_brady, l_st], dim=-1)], dim=-1).to(map_q21.dtype)  # [B, 9]


class _SafeNanToNumFn(torch.autograd.Function):
    """Replace non-finite entries in forward AND zero their gradients in backward (prevents 0 * NaN weight poisoning!)."""

    @staticmethod
    def forward(ctx, x: Tensor, nan_val: float, posinf_val: float, neginf_val: float) -> Tensor:
        finite = torch.isfinite(x)
        ctx.save_for_backward(finite)
        return torch.nan_to_num(x, nan=nan_val, posinf=posinf_val, neginf=neginf_val)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (finite,) = ctx.saved_tensors
        g = torch.where(finite & torch.isfinite(grad_out), grad_out, torch.zeros_like(grad_out))
        return g, None, None, None


def _safe_nan_to_num(x: Tensor, nan: float = 0.0, posinf: float = 400.0, neginf: float = -5.0) -> Tensor:
    return _SafeNanToNumFn.apply(x, float(nan), float(posinf), float(neginf))


def _fill_variate_for_fm(v_ctx: Tensor, anchor: Tensor, min_amp: float = 0.05) -> Tensor:
    """Strictly causal step-hold fill for any variate slot fed to Chronos-3 / Timestral."""
    out = _causal_ffill_map(v_ctx, anchor)
    if min_amp < 0.05:
        out = torch.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)
    return out.clamp(-1000.0, 1000.0)


class HAMBoundaryNet(nn.Module):
    """Multi-scale causal dilated 1D ConvNet over ALL 24 HAM channels + 5-bit modality vector."""

    def __init__(self, n_vars: int = N_HAM_CH, recent_len: int = 128, hor_len: int = 180, d_model: int = 256):
        super().__init__()
        self.recent_len = recent_len
        self.hor_len = hor_len
        # 3 * 24 (norm, obs, diff) + 5 mod_vec + 2 (mode_cuff, log_dt) = 79 channels
        in_c = 3 * n_vars + 7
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
        x24: Tensor,
        anc24: Tensor,
        sd24: Tensor,
        mod_vec: Tensor,
        mode_cuff: Tensor,
        dt_cuff: Tensor,
    ) -> tuple[Tensor, Tensor]:
        B, V, L = x24.shape
        rl = min(self.recent_len, L)
        sub = x24[:, :, -rl:]
        obs = torch.isfinite(sub)
        u = ((torch.where(obs, sub, anc24.unsqueeze(-1)) - anc24.unsqueeze(-1)) / sd24.unsqueeze(-1)).clamp(-250.0, 250.0)
        au = torch.abs(u)
        norm = torch.sign(u) * torch.log(au + torch.sqrt(au * au + 1.0))
        norm = torch.where(obs, norm, torch.zeros_like(norm)).clamp(-6.0, 6.0)
        diff = torch.zeros_like(norm)
        diff[:, :, 1:] = torch.where(obs[:, :, 1:] & obs[:, :, :-1], norm[:, :, 1:] - norm[:, :, :-1], torch.zeros_like(norm[:, :, 1:])).clamp(-4.0, 4.0)
        mv = mod_vec.unsqueeze(-1).expand(B, 5, rl)
        mc = mode_cuff[:, None, None].expand(B, 1, rl)
        dt = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, 1, rl)
        x = torch.cat([norm, obs.float(), diff, mv, mc, dt], dim=1)
        h = self.in_proj(x)
        for conv, norm_l in zip(self.convs, self.norms):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            h = h + norm_l(F.gelu(conv(F.pad(h, (pad, 0)))).transpose(1, 2)).transpose(1, 2)
        h_last = h[:, :, -1]
        return h_last, self.q_delta_head(h_last).view(B, self.hor_len, 21)


class _HAMMultiTargetFMHead(nn.Module):
    """Shared joint 6-target + coherent SBP/DBP + 9-CDF-event decoder on top of FM 6-target quantiles."""

    def __init__(self, hor_len: int, d_refine: int = 256):
        super().__init__()
        self.hor_len = hor_len
        self.b_delta_scale = nn.Parameter(torch.zeros(1))
        # MAP refinement head (d_refine + 21 base + 5 mod_vec + 4 step/scale/mode/dt)
        self.map_fuse = nn.Sequential(
            nn.Linear(d_refine + 21 + 9, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 21),
        )
        nn.init.zeros_(self.map_fuse[-1].weight)
        nn.init.zeros_(self.map_fuse[-1].bias)

        # Coherent SBP/DBP delta head [log_up_delta, log_dn_delta]
        self.bp_coh_head = nn.Sequential(
            nn.Linear(d_refine + 21 + 9, d_refine // 2),
            nn.GELU(),
            nn.Linear(d_refine // 2, 2),
        )
        nn.init.zeros_(self.bp_coh_head[-1].weight)
        nn.init.zeros_(self.bp_coh_head[-1].bias)

        # 5 auxiliary probabilistic targets (HR, ECG_ST_MV, ECG_QRS_MS, ECG_RMSSD, ECG_PPG_PTT_MS) x 7 quantiles!
        # Input: b_step (d_refine) + 5 * 7 FM base_rel (35) + 9 meta -> 5 * 7 delta
        self.aux5_fuse = nn.Sequential(
            nn.Linear(d_refine + 35 + 9, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 35),
        )
        nn.init.zeros_(self.aux5_fuse[-1].weight)
        nn.init.zeros_(self.aux5_fuse[-1].bias)

        # 9-event residual clinical alert head (added to detached CDF priors!)
        self.event_head = nn.Sequential(
            nn.Linear(d_refine + 7 * 3 + 12, d_refine),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_refine, 9),
        )
        nn.init.zeros_(self.event_head[-1].weight)
        nn.init.zeros_(self.event_head[-1].bias)

    def forward(
        self,
        fm_tgt_q21: Tensor,   # [B, 6, H, 21] native FM quantile forecasts for ALL 6 targets!
        b_glob: Tensor,       # [B, D]
        b_q_delta: Tensor,    # [B, H, 21]
        anchors8: Tensor,     # [B, 8]
        tgt_sc6: Tensor,      # [B, 6]
        mod_vec: Tensor,      # [B, 5]
        mode_cuff: Tensor,    # [B]
        dt_cuff: Tensor,      # [B]
    ) -> dict[str, Tensor]:
        B, H = fm_tgt_q21.shape[0], self.hor_len
        dev = fm_tgt_q21.device

        last_map = anchors8[:, 0]
        sc_map = tgt_sc6[:, 0:1]  # [B, 1]
        base_map_rel = ((fm_tgt_q21[:, 0] - last_map[:, None, None]) / sc_map[:, :, None]).clamp(-15.0, 15.0)

        t_pos = torch.linspace(0.0, 1.0, H, device=dev)[None, :, None].expand(B, -1, 1)
        log_sc = torch.log(sc_map)[:, :, None].expand(B, H, 1)
        m_feat = mode_cuff[:, None, None].expand(B, H, 1)
        dt_feat = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, H, 1)
        mv_step = mod_vec.unsqueeze(1).expand(B, H, 5)
        b_step = b_glob.unsqueeze(1).expand(B, H, -1)
        meta9 = torch.cat([mv_step, t_pos, log_sc, m_feat, dt_feat], dim=-1)  # [B, H, 9]

        map_in = torch.cat([b_step, base_map_rel, meta9], dim=-1)
        delta_map = self.map_fuse(map_in) + self.b_delta_scale * b_q_delta
        map_q21 = (last_map[:, None, None] + sc_map[:, :, None] * (base_map_rel + delta_map)).clamp(TGT_LO[0], TGT_HI[0])
        map_q21, _ = torch.sort(map_q21, dim=-1)
        map_q7 = map_q21[:, :, list(Q7_IN_Q21)]

        # Coherent SBP > MAP > DBP strictly guaranteed!
        coh_d = self.bp_coh_head(map_in)
        up_base = torch.log((anchors8[:, 6:7] - last_map[:, None]).clamp(10.0, 120.0))
        dn_base = torch.log((last_map[:, None] - anchors8[:, 7:8]).clamp(8.0, 80.0))
        map_med = map_q21[:, :, 10]
        sbp_med = map_med + torch.exp((up_base + coh_d[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((dn_base + coh_d[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))

        # 5 auxiliary probabilistic targets [HR, ST, QRS, RMSSD, PTT] -> [B, H, 5, 7]
        fm_aux5_q7 = fm_tgt_q21[:, 1:6, :, :][:, :, :, list(Q7_IN_Q21)].permute(0, 2, 1, 3)  # [B, H, 5, 7]
        anc5 = anchors8[:, 1:6][:, None, :, None]    # [B, 1, 5, 1]
        sc5 = tgt_sc6[:, 1:6][:, None, :, None]      # [B, 1, 5, 1]
        aux5_rel = ((fm_aux5_q7 - anc5) / sc5).clamp(-12.0, 12.0)
        aux5_delta = self.aux5_fuse(torch.cat([b_step, aux5_rel.reshape(B, H, 35), meta9], dim=-1)).view(B, H, 5, 7)
        aux5_q7 = anc5 + sc5 * (aux5_rel + aux5_delta)
        aux5_q7, _ = torch.sort(aux5_q7, dim=-1)

        lo5 = torch.tensor(TGT_LO[1:], device=dev, dtype=torch.float32).view(1, 1, 5, 1)
        hi5 = torch.tensor(TGT_HI[1:], device=dev, dtype=torch.float32).view(1, 1, 5, 1)
        aux5_q7 = torch.maximum(torch.minimum(aux5_q7, hi5), lo5)

        hr_q7 = aux5_q7[:, :, 0, :]      # [B, H, 7]
        ecg_q7 = aux5_q7[:, :, 1:5, :]   # [B, H, 4, 7] = [ST_MV, QRS_MS, RMSSD, PTT_MS]

        # 9 CDF-anchored clinical alerts!
        h_s, h_m = min(30, H), min(90, H)
        s1 = (map_q7[:, :h_s, :].amin(dim=1) - 65.0) / 10.0
        s2 = (map_q7[:, :h_m, :].amin(dim=1) - 65.0) / 10.0
        s3 = (map_q7.amin(dim=1) - 65.0) / 10.0
        ev_anc = torch.cat([
            torch.stack([
                (last_map - 65.0) / 10.0,
                (last_map - 60.0) / 10.0,
                sc_map.squeeze(-1) / 10.0,
                (map_med.amin(dim=1) - last_map) / 10.0,
                (hr_q7[:, :, 3].amax(dim=1) - 110.0) / 15.0,
                (50.0 - hr_q7[:, :, 3].amin(dim=1)) / 15.0,
                (torch.abs(ecg_q7[:, :, 0, 3] - anchors8[:, 2:3]).amax(dim=1) - 0.10) / 0.10,
            ], dim=-1),
            mod_vec,
        ], dim=-1)  # [B, 12]
        ev_res = self.event_head(torch.cat([b_glob, s1, s2, s3, ev_anc], dim=-1))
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
            "event_logits": event_logits,
            "hypo_logits": event_logits[:, :6],
        }


class SwinusHAMChronos3DoRA(nn.Module):
    """`swinus-ham-trend-1.5b`: Chronos-3 1.5B Native 6-Target + 10-Cov GroupSelfAttn + 24-ch BoundaryNet."""

    def __init__(self, backbone: nn.Module, hor_len: int, recent_len: int = 128, d_refine: int = 256):
        super().__init__()
        self.backbone = backbone
        self.hor_len = hor_len
        self.out_patch = int(backbone.chronos_config.output_patch_size)
        self.num_output_patches = math.ceil(hor_len / self.out_patch)
        q_src = np.asarray(backbone.chronos_config.quantiles, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))
        self.boundary_net = HAMBoundaryNet(n_vars=N_HAM_CH, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.head = _HAMMultiTargetFMHead(hor_len=hor_len, d_refine=d_refine)

    def forward(self, x24: Tensor, mod_vec: Tensor, anchors8: Tensor, mode_cuff: Tensor, dt_cuff: Tensor) -> dict[str, Tensor]:
        B, _, L = x24.shape
        anc24, sd24, tgt_sc6 = _compute_ham24_anchor_scale(x24, anchors8)
        # Assemble 16-variate foundation group: slots 0..5 = ALL 6 targets (causal filled!), slots 6..15 = 10 covariates
        fm_list = []
        for k, ci in enumerate(HAM_FM_IDX):
            if k < 6:
                fm_list.append(_fill_variate_for_fm(x24[:, ci, :], anchors8[:, k], min_amp=(0.01 if k == 2 else 0.05)))
            else:
                v_cov = x24[:, ci, :]
                fm_list.append(torch.where(torch.isfinite(v_cov), v_cov.clamp(-1000.0, 1000.0), v_cov))
        raw_fm = torch.stack(fm_list, dim=1)  # [B, 16, L]
        V = raw_fm.shape[1]
        gids = torch.arange(B, device=x24.device, dtype=torch.long).repeat_interleave(V)
        out_c3 = self.backbone(context=raw_fm.reshape(B * V, L), group_ids=gids, num_output_patches=self.num_output_patches)
        qp = out_c3.quantile_preds[:, :, : self.hor_len].float().permute(0, 2, 1).view(B, V, self.hor_len, -1)
        fm_tgt_q21 = _safe_nan_to_num(qp[:, :6, :, :][:, :, :, self.idx_q21], nan=0.0, posinf=400.0, neginf=-5.0)

        b_glob, b_q_delta = self.boundary_net(x24, anc24, sd24, mod_vec, mode_cuff, dt_cuff)
        return self.head(fm_tgt_q21, b_glob, b_q_delta, anchors8, tgt_sc6, mod_vec, mode_cuff, dt_cuff)


class SwinusHAMTimestral(nn.Module):
    """`swinus-ham-trend-209m`: Western Mistral Timestral (Apache-2.0) Native 6-ROLE_TARGET + 24-ch BoundaryNet."""

    def __init__(self, backbone: nn.Module, hor_len: int, recent_len: int = 128, d_refine: int = 256):
        super().__init__()
        self.backbone = backbone
        self.hor_len = hor_len
        self.ps = int(backbone.config.patch_size)
        self.horizon_patches = math.ceil(hor_len / self.ps)
        q_src = np.asarray(backbone.config.quantile_knots, dtype=np.float64)
        self.register_buffer("idx_q21", torch.tensor([int(np.argmin(np.abs(q_src - tq))) for tq in Q21_EXACT], dtype=torch.long))
        self.boundary_net = HAMBoundaryNet(n_vars=N_HAM_CH, recent_len=recent_len, hor_len=hor_len, d_model=d_refine)
        self.head = _HAMMultiTargetFMHead(hor_len=hor_len, d_refine=d_refine)

    def forward(self, x24: Tensor, mod_vec: Tensor, anchors8: Tensor, mode_cuff: Tensor, dt_cuff: Tensor) -> dict[str, Tensor]:
        from timestral.forecaster import pad_to_patch
        from timestral.model import ROLE_PAST_COV, ROLE_TARGET

        B, _, L = x24.shape
        dev = x24.device
        anc24, sd24, tgt_sc6 = _compute_ham24_anchor_scale(x24, anchors8)
        rows_l, mask_l = [], []
        for k, ci in enumerate(HAM_FM_IDX):
            if k < 6:
                vf = _fill_variate_for_fm(x24[:, ci, :], anchors8[:, k], min_amp=(0.01 if k == 2 else 0.05))
                ob = torch.isfinite(vf)
                rows_l.append(torch.where(ob, vf, anchors8[:, k : k + 1]))
                mask_l.append(ob)
            else:
                ob = torch.isfinite(x24[:, ci, :])
                rows_l.append(torch.where(ob, x24[:, ci, :], torch.zeros_like(x24[:, ci, :])))
                mask_l.append(ob)
        rows = torch.stack(rows_l, dim=1)  # [B, 16, L]
        mask = torch.stack(mask_l, dim=1)
        rows, mask = pad_to_patch(rows, mask, self.ps)
        V = rows.shape[1]
        gids = torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(V)
        roles = [ROLE_TARGET] * 6 + [ROLE_PAST_COV] * (V - 6)
        rids = torch.tensor(roles, dtype=torch.long, device=dev).repeat(B)

        q_all = self.backbone.predict_block(rows.reshape(B * V, -1), mask.reshape(B * V, -1), gids, self.horizon_patches, role_ids=rids)
        q_bv = q_all.view(B, V, -1, q_all.shape[-1])[:, :, : self.hor_len, :].float()
        fm_tgt_q21 = _safe_nan_to_num(q_bv[:, :6, :, :][:, :, :, self.idx_q21], nan=0.0, posinf=400.0, neginf=-5.0)

        b_glob, b_q_delta = self.boundary_net(x24, anc24, sd24, mod_vec, mode_cuff, dt_cuff)
        return self.head(fm_tgt_q21, b_glob, b_q_delta, anchors8, tgt_sc6, mod_vec, mode_cuff, dt_cuff)


class SwinusHAMDeltaNet(nn.Module):
    """`swinus-ham-trend-60m-deltanet`: Pure-Scratch 24-ch Exact Chunkwise WY Gated DeltaNet + MS-Conv."""

    def __init__(
        self,
        ctx_len: int,
        hor_len: int,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 6,
        patch_len: int = 12,
        chunk_size: int = 12,
        recent_len: int = 128,
        drop: float = 0.10,
    ):
        super().__init__()
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_len = patch_len
        self.n_vars = N_HAM_CH
        self.patch_proj = nn.Linear(2 * patch_len + 7, d_model)
        self.var_emb = nn.Parameter(torch.randn(1, N_HAM_CH, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            HemodynamicGatedDeltaBlock(d_model, n_heads=n_heads, chunk_size=chunk_size, drop=drop, use_ms_conv=True)
            for _ in range(depth)
        ])
        self.out_norm = RMSNorm(d_model)
        self.boundary_net = HAMBoundaryNet(n_vars=N_HAM_CH, recent_len=recent_len, hor_len=hor_len, d_model=d_model)

        self.fuse = nn.Sequential(
            nn.Linear(3 * d_model + 7, d_model * 2),
            RMSNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
        )
        self.map_q21_head = nn.Linear(d_model * 2, hor_len * 21)
        self.bp_coh_head = nn.Linear(d_model * 2, hor_len * 2)
        nn.init.zeros_(self.bp_coh_head.weight)
        nn.init.zeros_(self.bp_coh_head.bias)
        self.aux5_q7_head = nn.Linear(d_model * 2, hor_len * 5 * 7)
        self.event_head = nn.Linear(d_model * 2 + 12, 9)
        nn.init.zeros_(self.event_head.weight)
        nn.init.zeros_(self.event_head.bias)

        self.register_buffer("L_cumsum_21", torch.tril(torch.ones(21, 21, dtype=torch.float32)).T)
        self.register_buffer("L_cumsum_7", torch.tril(torch.ones(7, 7, dtype=torch.float32)).T)

    def forward(self, x24: Tensor, mod_vec: Tensor, anchors8: Tensor, mode_cuff: Tensor, dt_cuff: Tensor) -> dict[str, Tensor]:
        B, V, L = x24.shape
        dev = x24.device
        anc24, sd24, tgt_sc6 = _compute_ham24_anchor_scale(x24, anchors8)
        obs = torch.isfinite(x24)
        u = ((torch.where(obs, x24, anc24.unsqueeze(-1)) - anc24.unsqueeze(-1)) / sd24.unsqueeze(-1)).clamp(-250.0, 250.0)
        au = torch.abs(u)
        x_loc = torch.where(obs, torch.sign(u) * torch.log(au + torch.sqrt(au * au + 1.0)), torch.zeros_like(u)).clamp(-6.0, 6.0)
        obs_f = obs.float()

        P = self.patch_len
        pad_l = (P - (L % P)) % P
        xl_p = F.pad(x_loc, (pad_l, 0)) if pad_l > 0 else x_loc
        om_p = F.pad(obs_f, (pad_l, 0)) if pad_l > 0 else obs_f
        T = xl_p.shape[-1] // P
        mv = mod_vec[:, None, None, :].expand(B, V, T, 5)
        mc = mode_cuff[:, None, None, None].expand(B, V, T, 1)
        dt = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None, None].expand(B, V, T, 1)
        p_in = torch.cat([xl_p.view(B, V, T, P), om_p.view(B, V, T, P), mv, mc, dt], dim=-1)
        h = self.patch_proj(p_in) + self.var_emb
        for blk in self.blocks:
            h, _ = blk(h)
        h = self.out_norm(h)
        # Pool target variate tokens (slots HAM_TGT_IDX) + global variate mean!
        tgt_tok = h[:, list(HAM_TGT_IDX), -1, :].mean(dim=1)  # [B, D]
        glb_tok = h[:, :, :, :].mean(dim=(1, 2))               # [B, D]
        b_glob, b_q_delta = self.boundary_net(x24, anc24, sd24, mod_vec, mode_cuff, dt_cuff)

        sc_map = tgt_sc6[:, 0:1]
        fused = self.fuse(torch.cat([tgt_tok, glb_tok, b_glob, mod_vec, mode_cuff[:, None], torch.log(sc_map)], dim=-1))

        # Non-crossing MAP q21 via lower-triangular MatMul!
        rq21 = self.map_q21_head(fused).view(B, self.hor_len, 21) + 0.1 * b_q_delta
        inc21 = torch.cat([rq21[:, :, :1], F.softplus(rq21[:, :, 1:] - 1.5) * 0.25], dim=-1)
        rel21 = torch.matmul(inc21, self.L_cumsum_21)
        rel21 = rel21 - rel21[:, :, 10:11] + rq21[:, :, 10:11] * 0.1  # center smoothly!
        last_map = anchors8[:, 0]
        map_q21 = (last_map[:, None, None] + sc_map[:, :, None] * rel21).clamp(TGT_LO[0], TGT_HI[0])
        map_q7 = map_q21[:, :, list(Q7_IN_Q21)]
        map_med = map_q21[:, :, 10]

        coh_d = self.bp_coh_head(fused).view(B, self.hor_len, 2)
        up_base = torch.log((anchors8[:, 6:7] - last_map[:, None]).clamp(10.0, 120.0))
        dn_base = torch.log((last_map[:, None] - anchors8[:, 7:8]).clamp(8.0, 80.0))
        sbp_med = map_med + torch.exp((up_base + coh_d[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((dn_base + coh_d[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))

        # Non-crossing 5 auxiliary targets [HR, ST, QRS, RMSSD, PTT] x 7 quantiles!
        rq5 = self.aux5_q7_head(fused).view(B, self.hor_len, 5, 7)
        inc5 = torch.cat([rq5[:, :, :, :1], F.softplus(rq5[:, :, :, 1:] - 1.2) * 0.35], dim=-1)
        rel5 = torch.matmul(inc5, self.L_cumsum_7)
        rel5 = rel5 - rel5[:, :, :, 3:4] + rq5[:, :, :, 3:4] * 0.1
        anc5 = anchors8[:, 1:6][:, None, :, None]
        sc5 = tgt_sc6[:, 1:6][:, None, :, None]
        lo5 = torch.tensor(TGT_LO[1:], device=dev, dtype=torch.float32).view(1, 1, 5, 1)
        hi5 = torch.tensor(TGT_HI[1:], device=dev, dtype=torch.float32).view(1, 1, 5, 1)
        aux5_q7 = torch.maximum(torch.minimum(anc5 + sc5 * rel5, hi5), lo5)
        hr_q7 = aux5_q7[:, :, 0, :]
        ecg_q7 = aux5_q7[:, :, 1:5, :]

        ev_anc = torch.cat([
            torch.stack([
                (last_map - 65.0) / 10.0,
                (last_map - 60.0) / 10.0,
                sc_map.squeeze(-1) / 10.0,
                (map_med.amin(dim=1) - last_map) / 10.0,
                (hr_q7[:, :, 3].amax(dim=1) - 110.0) / 15.0,
                (50.0 - hr_q7[:, :, 3].amin(dim=1)) / 15.0,
                (torch.abs(ecg_q7[:, :, 0, 3] - anchors8[:, 2:3]).amax(dim=1) - 0.10) / 0.10,
            ], dim=-1),
            mod_vec,
        ], dim=-1)
        event_logits = _ham_cdf_event_priors(map_q21, hr_q7, ecg_q7[:, :, 0, :], anchors8[:, 2], self.hor_len) + self.event_head(torch.cat([fused, ev_anc], dim=-1))

        return {
            "q21": map_q21,
            "q7": map_q7,
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_q7[:, :, 3],
            "hr_q7": hr_q7,
            "ecg_q7": ecg_q7,
            "scale": sc_map.squeeze(-1),
            "event_logits": event_logits,
            "hypo_logits": event_logits[:, :6],
        }


class SwinusHAMEdgeModel(nn.Module):
    """`swinus-ham-edge-14m`: Pure Standard-Ops 24-ch Any-Subset Browser/Rust-WASM Forecaster (`~12 MB` INT8!).

    100% ONNX opset-17 & pure Rust-WASM native (`Conv1d`, `Linear`, `LayerNorm`, `GELU`, `MatMul`, `Softplus`;
    ZERO `torch.sort`, ZERO `aten::asinh`). Supports distillation from `swinus-ham-trend-1.5b`!
    """

    def __init__(
        self,
        ctx_len: int = 360,
        hor_len: int = 180,
        patch_len: int = 12,
        d_model: int = 256,
        depth: int = 5,
        n_heads: int = 8,
        recent_len: int = 128,
        drop: float = 0.06,
    ):
        super().__init__()
        self.n_vars = N_HAM_CH
        self.ctx_len = ctx_len
        self.hor_len = hor_len
        self.patch_len = patch_len
        self.recent_len = min(recent_len, ctx_len)

        # Stream 1: Patch Transformer over ALL 24 channels (local arcsinh + mask + 7 mode/dt/mod_vec)
        self.patch_in = nn.Sequential(
            nn.Linear(2 * N_HAM_CH * patch_len + 7, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        n_patches = math.ceil(ctx_len / patch_len)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.blocks = nn.ModuleList([EdgeTransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)

        # Stream 2: Lossless 128-step Causal Dilated Boundary Conv (pure LayerNorm for Rust-WASM!)
        self.bnd_in = nn.Conv1d(3 * N_HAM_CH + 7, d_model, kernel_size=1)
        self.bnd_convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, dilation=d) for d in (1, 2, 4, 8, 16)
        ])
        self.bnd_lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(5)])

        self.fuse = nn.Sequential(
            nn.Linear(2 * d_model + 7, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
        )
        self.q21_raw = nn.Linear(d_model * 2, hor_len * 21)
        self.bp_coh_raw = nn.Linear(d_model * 2, hor_len * 2)
        nn.init.zeros_(self.bp_coh_raw.weight)
        nn.init.zeros_(self.bp_coh_raw.bias)
        self.aux5_q7_raw = nn.Linear(d_model * 2, hor_len * 5 * 7)
        self.event_head = nn.Linear(d_model * 2 + 12, 9)
        nn.init.zeros_(self.event_head.weight)
        nn.init.zeros_(self.event_head.bias)

        self.register_buffer("L_cumsum_21", torch.tril(torch.ones(21, 21, dtype=torch.float32)).T)
        self.register_buffer("L_cumsum_7", torch.tril(torch.ones(7, 7, dtype=torch.float32)).T)
        self.register_buffer("lo5_buf", torch.tensor(TGT_LO[1:], dtype=torch.float32).view(1, 1, 5, 1))
        self.register_buffer("hi5_buf", torch.tensor(TGT_HI[1:], dtype=torch.float32).view(1, 1, 5, 1))

    def forward_onnx_tensors(
        self,
        x24: Tensor,       # [B, 24, L]
        mod_vec: Tensor,   # [B, 5]
        anchors8: Tensor,  # [B, 8]
        mode_cuff: Tensor, # [B]
        dt_cuff: Tensor,   # [B]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, V, L = x24.shape
        anc24, sd24, tgt_sc6 = _compute_ham24_anchor_scale(x24, anchors8)
        sc_map = tgt_sc6[:, 0:1]

        obs = torch.isfinite(x24)
        u = ((torch.where(obs, x24, anc24.unsqueeze(-1)) - anc24.unsqueeze(-1)) / sd24.unsqueeze(-1)).clamp(-250.0, 250.0)
        au = torch.abs(u)
        x_loc = torch.where(obs, torch.sign(u) * torch.log(au + torch.sqrt(au * au + 1.0)), torch.zeros_like(u)).clamp(-6.0, 6.0)
        obs_f = obs.float()

        # Stream 1: Patch Transformer
        P = self.patch_len
        pad_l = (P - (L % P)) % P
        xl_p = F.pad(x_loc, (pad_l, 0)) if pad_l > 0 else x_loc
        om_p = F.pad(obs_f, (pad_l, 0)) if pad_l > 0 else obs_f
        N = xl_p.shape[-1] // P
        mv_p = mod_vec[:, None, :].expand(B, N, 5)
        mc_p = mode_cuff[:, None, None].expand(B, N, 1)
        dt_p = (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, N, 1)
        p_in = torch.cat([
            xl_p.view(B, V, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            om_p.view(B, V, N, P).permute(0, 2, 1, 3).reshape(B, N, -1),
            mv_p, mc_p, dt_p,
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
            mod_vec[:, :, None].expand(B, 5, rl),
            mode_cuff[:, None, None].expand(B, 1, rl),
            (torch.log(1.0 + dt_cuff.clamp_min(0.0)) / 5.0)[:, None, None].expand(B, 1, rl),
        ], dim=1)
        bh = self.bnd_in(bx)
        for conv, ln in zip(self.bnd_convs, self.bnd_lns):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            hn = F.gelu(conv(F.pad(bh, (pad, 0))))
            bh = bh + ln(hn.transpose(1, 2)).transpose(1, 2)
        b_last = bh[:, :, -1]

        fused = self.fuse(torch.cat([g_tok, b_last, mod_vec, mode_cuff[:, None], torch.log(sc_map)], dim=-1))

        # Non-crossing MAP q21 via lower-triangular MatMul (ZERO torch.sort!)
        rq21 = self.q21_raw(fused).view(B, self.hor_len, 21)
        inc21 = torch.cat([rq21[:, :, :1], F.softplus(rq21[:, :, 1:] - 1.5) * 0.25], dim=-1)
        rel21 = torch.matmul(inc21, self.L_cumsum_21)
        last_map = anchors8[:, 0]
        map_q21 = (last_map[:, None, None] + sc_map[:, :, None] * rel21).clamp(TGT_LO[0], TGT_HI[0])
        map_med = map_q21[:, :, 10]

        coh_d = self.bp_coh_raw(fused).view(B, self.hor_len, 2)
        up_base = torch.log((anchors8[:, 6:7] - last_map[:, None]).clamp(10.0, 120.0))
        dn_base = torch.log((last_map[:, None] - anchors8[:, 7:8]).clamp(8.0, 80.0))
        sbp_med = map_med + torch.exp((up_base + coh_d[:, :, 0] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((dn_base + coh_d[:, :, 1] * 0.4).clamp(math.log(4.0), math.log(100.0)))

        # Non-crossing 5 auxiliary targets [HR, ST, QRS, RMSSD, PTT] x 7 quantiles!
        rq5 = self.aux5_q7_raw(fused).view(B, self.hor_len, 5, 7)
        inc5 = torch.cat([rq5[:, :, :, :1], F.softplus(rq5[:, :, :, 1:] - 1.2) * 0.35], dim=-1)
        rel5 = torch.matmul(inc5, self.L_cumsum_7)
        anc5 = anchors8[:, 1:6][:, None, :, None]
        sc5 = tgt_sc6[:, 1:6][:, None, :, None]
        aux5_q7 = torch.maximum(torch.minimum(anc5 + sc5 * rel5, self.hi5_buf), self.lo5_buf)
        hr_q7 = aux5_q7[:, :, 0, :]
        ecg_q7 = aux5_q7[:, :, 1:5, :]

        ev_anc = torch.cat([
            torch.stack([
                (last_map - 65.0) / 10.0,
                (last_map - 60.0) / 10.0,
                sc_map.squeeze(-1) / 10.0,
                (map_med.amin(dim=1) - last_map) / 10.0,
                (hr_q7[:, :, 3].amax(dim=1) - 110.0) / 15.0,
                (50.0 - hr_q7[:, :, 3].amin(dim=1)) / 15.0,
                (torch.abs(ecg_q7[:, :, 0, 3] - anchors8[:, 2:3]).amax(dim=1) - 0.10) / 0.10,
            ], dim=-1),
            mod_vec,
        ], dim=-1)
        event_logits = _ham_cdf_event_priors(map_q21, hr_q7, ecg_q7[:, :, 0, :], anchors8[:, 2], self.hor_len) + self.event_head(torch.cat([fused, ev_anc], dim=-1))
        return map_q21, sbp_med, dbp_med, hr_q7, ecg_q7, event_logits

    def forward(self, x24: Tensor, mod_vec: Tensor, anchors8: Tensor, mode_cuff: Tensor, dt_cuff: Tensor) -> dict[str, Tensor]:
        _, _, tgt_sc6 = _compute_ham24_anchor_scale(x24, anchors8)
        map_q21, sbp_med, dbp_med, hr_q7, ecg_q7, event_logits = self.forward_onnx_tensors(x24, mod_vec, anchors8, mode_cuff, dt_cuff)
        return {
            "q21": map_q21,
            "q7": map_q21[:, :, list(Q7_IN_Q21)],
            "sbp_med": sbp_med,
            "dbp_med": dbp_med,
            "hr_med": hr_q7[:, :, 3],
            "hr_q7": hr_q7,
            "ecg_q7": ecg_q7,
            "scale": tgt_sc6[:, 0],
            "event_logits": event_logits,
            "hypo_logits": event_logits[:, :6],
        }


def _pinball_q7(pred_q7: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    q = torch.tensor(Q7_LEVELS, device=pred_q7.device, dtype=torch.float32).view(*([1] * (pred_q7.ndim - 1)), 7)
    err = target.float().unsqueeze(-1) - pred_q7.float()
    loss = torch.maximum(q * err, (q - 1.0) * err).mean(dim=-1)
    return (loss * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def _ham_pairwise_event_rank_loss(logits: Tensor, targets: Tensor, mask: Tensor, last_map: Tensor, last_hr: Tensor) -> Tensor:
    """Pairwise AUROC surrogate over new-onset Hypo (<65/<60), Tachy (>110), Brady (<50), Acute ST Shift."""
    loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    cnt = 0
    for k in range(logits.shape[1]):
        if k < 6:
            thr = 65.0 if k < 3 else 60.0
            ok = (mask[:, k] > 0.5) & (last_map >= thr + 5.0)
        elif k == 6:
            ok = (mask[:, k] > 0.5) & (last_hr <= 105.0)
        elif k == 7:
            ok = (mask[:, k] > 0.5) & (last_hr >= 55.0)
        else:
            ok = mask[:, k] > 0.5
        if ok.sum() < 4:
            continue
        yt = targets[ok, k]
        lg = logits[ok, k].float()
        pos, neg = lg[yt > 0.5], lg[yt <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            continue
        loss = loss + F.softplus(-(pos[:, None] - neg[None, :])).mean()
        cnt += 1
    return loss / max(cnt, 1)


def _ham_trend_loss(
    out: dict[str, Tensor],
    batch: dict[str, Tensor],
    fredf_w: float = 0.08,
    deriv_w: float = 0.06,
    ps_w: float = 0.05,
    calib_w: float = 0.05,
    teacher_out: dict[str, Tensor] | None = None,
    kd_weight: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    y6 = batch["y_6"].float()
    m6 = batch["y_6_mask"].float()
    anc8 = batch["anchors8"].float()

    # 1. Primary MAP 21-quantile pinball + FreDF + deriv + PS + Cov90/Cov50 calibration
    l_map = _pinball_q21(out["q21"], y6[:, :, 0], m6[:, :, 0])
    l_shape = _fredf_deriv_ps_calib_loss(
        out["q21"], y6[:, :, 0], m6[:, :, 0], anc8[:, 0], out["scale"],
        fredf_w=fredf_w, deriv_w=deriv_w, ps_w=ps_w, calib_w=calib_w,
    )

    # 2. Coherent SBP & DBP SmoothL1
    ybp = batch["y_bp2"].float()
    mbp = batch["y_bp2_mask"].float()
    l_sbp = (F.smooth_l1_loss(out["sbp_med"].float(), ybp[:, :, 0], beta=3.0, reduction="none") * mbp[:, :, 0]).sum() / mbp[:, :, 0].sum().clamp_min(1.0)
    l_dbp = (F.smooth_l1_loss(out["dbp_med"].float(), ybp[:, :, 1], beta=2.0, reduction="none") * mbp[:, :, 1]).sum() / mbp[:, :, 1].sum().clamp_min(1.0)

    # 3. Probabilistic HR (7 quantiles)
    l_hr = _pinball_q7(out["hr_q7"], y6[:, :, 1], m6[:, :, 1])

    # 4. Probabilistic 4-Channel ECG Electrophysiology [ST_MV, QRS_MS, RMSSD, PTT_MS] (normalized balanced scales!)
    ecg_terms = []
    for j, denom in enumerate(ECG_LOSS_NORM):
        mj = m6[:, :, 2 + j]
        if mj.sum() > 5.0:
            ecg_terms.append(_pinball_q7(out["ecg_q7"][:, :, j, :] / denom, y6[:, :, 2 + j] / denom, mj))
    l_ecg = (sum(ecg_terms) / len(ecg_terms)) if ecg_terms else torch.zeros((), device=y6.device)

    # 5. 9 Clinical Deterioration Event BCE + New-Onset Pairwise Ranking Loss
    ev_y = batch["event_y"].float()
    ev_m = batch["event_mask"].float()
    l_ev_bce = (F.binary_cross_entropy_with_logits(out["event_logits"].float(), ev_y, reduction="none") * ev_m).sum() / ev_m.sum().clamp_min(1.0)
    l_ev_rank = _ham_pairwise_event_rank_loss(out["event_logits"], ev_y, ev_m, anc8[:, 0], anc8[:, 1])

    total = (
        l_map
        + l_shape
        + 0.08 * l_sbp
        + 0.08 * l_dbp
        + 0.14 * l_hr
        + 0.90 * l_ecg
        + 0.25 * l_ev_bce
        + 0.18 * l_ev_rank
    )

    l_kd_val = 0.0
    if teacher_out is not None and kd_weight > 0.0:
        with torch.no_grad():
            t_q21 = teacher_out["q21"].float()
            t_hr7 = teacher_out["hr_q7"].float()
            t_ecg7 = teacher_out["ecg_q7"].float()
            t_sbp = teacher_out["sbp_med"].float()
            t_dbp = teacher_out["dbp_med"].float()
            t_ev = torch.sigmoid(teacher_out["event_logits"].float())
        kd_map = F.smooth_l1_loss(out["q21"].float(), t_q21, beta=2.0)
        kd_hr = F.smooth_l1_loss(out["hr_q7"].float(), t_hr7, beta=2.0)
        denom_t = torch.tensor(ECG_LOSS_NORM, device=y6.device, dtype=torch.float32).view(1, 1, 4, 1)
        kd_ecg = F.smooth_l1_loss(out["ecg_q7"].float() / denom_t, t_ecg7 / denom_t, beta=0.5)
        kd_bp = 0.5 * (F.smooth_l1_loss(out["sbp_med"].float(), t_sbp, beta=3.0) + F.smooth_l1_loss(out["dbp_med"].float(), t_dbp, beta=2.0))
        kd_ev = F.binary_cross_entropy_with_logits(out["event_logits"].float(), t_ev)
        l_kd = kd_map + 0.15 * kd_hr + 0.80 * kd_ecg + 0.12 * kd_bp + 0.30 * kd_ev
        total = (1.0 - kd_weight) * total + kd_weight * l_kd
        l_kd_val = float(l_kd.item())

    return total, {
        "map": float(l_map.item()),
        "hr": float(l_hr.item()),
        "ecg": float(l_ecg.item()),
        "ev": float(l_ev_bce.item()),
        "kd": l_kd_val,
    }


def _crps_q7_np(y_true: np.ndarray, q7: np.ndarray, mask: np.ndarray) -> float:
    ok = mask > 0.5
    if int(ok.sum()) == 0:
        return float("nan")
    q = np.asarray(Q7_LEVELS, dtype=np.float64)[None, :]
    err = y_true[ok][:, None].astype(np.float64) - q7[ok].astype(np.float64)
    pb = np.maximum(q * err, (q - 1.0) * err)
    return float(2.0 * np.mean(pb))


@torch.no_grad()
def evaluate_ham_trend(
    model: nn.Module,
    store_dir: Path,
    ctx_len: int,
    origin_ctx_len: int,
    hor_len: int,
    val_stride: int,
    cuff_interval_steps: int,
    batch_size: int,
    device: torch.device,
    gate: EvaluationGate,
    run_blind_controls: bool = False,
) -> dict[str, Any]:
    model.eval()
    results: dict[str, Any] = {}
    for mode in ("inv_full", "cuff_ecg", "ecg_only", "bp_no_ecg"):
        ds = SwinusHAMTrendDataset(
            store_dir=store_dir, split="val", ctx_len=ctx_len, origin_ctx_len=origin_ctx_len,
            hor_len=hor_len, stride=val_stride, max_origins_per_rec=12, mode=mode,
            cuff_interval_steps=cuff_interval_steps, gate=gate,
        )
        if len(ds) == 0:
            continue
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=3, pin_memory=True)

        def _run_pass(control: str = "real") -> dict[str, Any]:
            y_map_l, q7_l, lm_l, hy_l, hm_l, hlog_l, pid_l = [], [], [], [], [], [], []
            ev_y_l, ev_m_l, ev_log_l = [], [], []
            sbp_e, dbp_e = [], []
            hr_y_l, hr_q7_l, hr_m_l = [], [], []
            ecg_e: list[list[np.ndarray]] = [[] for _ in range(4)]

            for batch in loader:
                x24 = batch["x24"].to(device, non_blocking=True)
                mv = batch["mod_vec"].to(device, non_blocking=True)
                anc8 = batch["anchors8"].to(device, non_blocking=True)
                mc = batch["mode_cuff"].to(device, non_blocking=True)
                dt = batch["dt_cuff"].to(device, non_blocking=True)

                if control == "noise":
                    ok = torch.isfinite(x24)
                    x24 = torch.where(ok, anc8[:, 0:1, None] + torch.randn_like(x24) * 15.0, x24)
                elif control == "zero":
                    x24 = torch.where(torch.isfinite(x24), torch.zeros_like(x24), x24)
                elif control == "mismatch":
                    x24 = torch.roll(x24, shifts=1, dims=0)
                elif control == "shuffled":
                    perm = torch.randperm(x24.shape[-1], device=device)
                    x24 = x24[:, :, perm]
                elif control == "prior_only":
                    x24 = torch.full_like(x24, float("nan"))
                    mv = torch.zeros_like(mv)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(x24, mv, anc8, mc, dt)

                y6 = batch["y_6"].numpy()
                m6 = batch["y_6_mask"].numpy()
                y_map_l.append(np.where(m6[:, :, 0] > 0.5, y6[:, :, 0], np.nan))
                q7_l.append(out["q7"].float().cpu().numpy())
                lm_l.append(batch["anchors8"][:, 0].numpy())
                ev_y = batch["event_y"].numpy()
                ev_m = batch["event_mask"].numpy()
                ev_log = out["event_logits"].float().cpu().numpy()
                hy_l.append(ev_y[:, :6])
                hm_l.append(ev_m[:, :6])
                hlog_l.append(ev_log[:, :6])
                ev_y_l.append(ev_y)
                ev_m_l.append(ev_m)
                ev_log_l.append(ev_log)
                pid_l.append(batch["pid"].numpy())

                ybp = batch["y_bp2"].numpy()
                mbp = batch["y_bp2_mask"].numpy()
                if (mbp[:, :, 0] > 0.5).any():
                    sbp_e.append(np.abs(out["sbp_med"].float().cpu().numpy()[mbp[:, :, 0] > 0.5] - ybp[:, :, 0][mbp[:, :, 0] > 0.5]))
                if (mbp[:, :, 1] > 0.5).any():
                    dbp_e.append(np.abs(out["dbp_med"].float().cpu().numpy()[mbp[:, :, 1] > 0.5] - ybp[:, :, 1][mbp[:, :, 1] > 0.5]))

                hr_y_l.append(y6[:, :, 1])
                hr_q7_l.append(out["hr_q7"].float().cpu().numpy())
                hr_m_l.append(m6[:, :, 1])

                ecg_med = out["ecg_q7"][:, :, :, 3].float().cpu().numpy()  # [B, H, 4]
                for j in range(4):
                    mj = m6[:, :, 2 + j] > 0.5
                    if mj.any():
                        ecg_e[j].append(np.abs(ecg_med[:, :, j][mj] - y6[:, :, 2 + j][mj]))

            y_map = np.concatenate(y_map_l, axis=0)
            q7 = np.concatenate(q7_l, axis=0)
            lm = np.concatenate(lm_l, axis=0)
            hy = np.concatenate(hy_l, axis=0)
            hm = np.concatenate(hm_l, axis=0)
            hlog = np.concatenate(hlog_l, axis=0)
            pids = np.concatenate(pid_l, axis=0)
            probs = 1.0 / (1.0 + np.exp(-np.clip(hlog, -30.0, 30.0)))

            rep = evaluate_predictions_full(y_map, q7, lm, hy, hm, pids, hor_len, hypo_probs_override=probs)
            rep["sbp_mae"] = round(float(np.mean(np.concatenate(sbp_e))) if sbp_e else float("nan"), 3)
            rep["dbp_mae"] = round(float(np.mean(np.concatenate(dbp_e))) if dbp_e else float("nan"), 3)

            hr_y = np.concatenate(hr_y_l, axis=0)
            hr_q7 = np.concatenate(hr_q7_l, axis=0)
            hr_m = np.concatenate(hr_m_l, axis=0)
            ok_hr = hr_m > 0.5
            rep["hr_mae"] = round(float(np.mean(np.abs(hr_q7[:, :, 3][ok_hr] - hr_y[ok_hr]))) if ok_hr.any() else float("nan"), 3)
            rep["hr_crps"] = round(_crps_q7_np(hr_y, hr_q7, hr_m), 4)

            for j, nm in enumerate(("ecg_st_mae_mv", "ecg_qrs_mae_ms", "ecg_rmssd_mae_ms", "ecg_ptt_mae_ms")):
                rep[nm] = round(float(np.mean(np.concatenate(ecg_e[j]))) if ecg_e[j] else float("nan"), 4)

            # Extra cardiac alerts AUROC/AUPRC (Tachy110, Brady50, AcuteST)
            ev_y_a = np.concatenate(ev_y_l, axis=0)
            ev_m_a = np.concatenate(ev_m_l, axis=0)
            ev_p_a = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(ev_log_l, axis=0), -30.0, 30.0)))
            for idx_e, key_e in ((6, "tachy110"), (7, "brady50"), (8, "acute_st")):
                ok_e = ev_m_a[:, idx_e] > 0.5
                if ok_e.sum() >= 20 and len(np.unique(ev_y_a[ok_e, idx_e])) == 2:
                    au, ap = auroc_auprc(ev_y_a[ok_e, idx_e].astype(int), ev_p_a[ok_e, idx_e])
                    rep[f"{key_e}_auroc"] = round(float(au), 4)
                    rep[f"{key_e}_auprc"] = round(float(ap), 4)
            return rep

        results[mode] = _run_pass("real")
        if run_blind_controls and mode == "inv_full":
            results["signal_blind_controls"] = {
                c: round(float(_run_pass(c)["crps"]), 4) for c in ("noise", "zero", "mismatch", "shuffled", "prior_only")
            }
    return results


def export_ham_edge_onnx(model: SwinusHAMEdgeModel, out_dir: Path, model_name: str, ctx_len: int) -> dict[str, Any]:
    """Export `swinus-ham-edge` to FP32 + Selective QUInt8 ONNX opset-17 & benchmark CPU latency."""
    m_cpu = model.cpu().eval()

    class _Wrap(nn.Module):
        def __init__(self, m: SwinusHAMEdgeModel):
            super().__init__()
            self.m = m

        def forward(self, x24: Tensor, mv: Tensor, a8: Tensor, mc: Tensor, dt: Tensor):
            return self.m.forward_onnx_tensors(x24, mv, a8, mc, dt)

    wrap = _Wrap(m_cpu).eval()
    dummy = (
        torch.full((1, N_HAM_CH, ctx_len), 80.0),
        torch.ones((1, 5)),
        torch.tensor([[80.0, 76.0, 0.0, 90.0, 30.0, 190.0, 118.0, 62.0]]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
    )
    fp32_p = out_dir / f"{model_name}_fp32.onnx"
    int8_p = out_dir / f"{model_name}_int8.onnx"
    torch.onnx.export(
        wrap, dummy, str(fp32_p),
        input_names=["x24", "mod_vec", "anchors8", "mode_cuff", "dt_cuff"],
        output_names=["map_q21", "sbp_med", "dbp_med", "hr_q7", "ecg_q7", "event_logits"],
        dynamic_axes={k: {0: "B"} for k in ("x24", "mod_vec", "anchors8", "mode_cuff", "dt_cuff")},
        opset_version=17, dynamo=False,
    )
    info: dict[str, Any] = {"fp32_mb": round(fp32_p.stat().st_size / 1e6, 2)}
    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        om = onnx.load(str(fp32_p))
        excl = [
            n.name for n in om.graph.node
            if any(k in n.name.lower() for k in ("q21_raw", "bp_coh_raw", "aux5_q7_raw", "event_head", "l_cumsum"))
            or any("L_cumsum" in inp for inp in n.input)
        ]
        quantize_dynamic(
            str(fp32_p), str(int8_p), weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=excl, per_channel=True,
        )
        info["int8_mb"] = round(int8_p.stat().st_size / 1e6, 2)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        feeds = dict(zip(["x24", "mod_vec", "anchors8", "mode_cuff", "dt_cuff"], [d.numpy() for d in dummy]))
        sess = ort.InferenceSession(str(int8_p), sess_options=so, providers=["CPUExecutionProvider"])
        for _ in range(3):
            sess.run(None, feeds)
        t0 = time.perf_counter()
        for _ in range(30):
            o = sess.run(None, feeds)
        info["cpu_ms_per_patient"] = round((time.perf_counter() - t0) * 1000.0 / 30.0, 2)
        with torch.no_grad():
            pt_o = wrap(*dummy)[0].numpy()
        info["int8_map_max_abs_diff"] = round(float(np.max(np.abs(o[0] - pt_o))), 4)
    except Exception as e:
        info["onnxruntime_note"] = repr(e)
    return info


def build_ham_trend_model(
    arch: str,
    hf_repo: str,
    ctx_len: int,
    hor_len: int,
    d_model: int,
    depth: int,
    n_heads: int,
    patch_len: int,
    chunk_size: int,
    drop: float,
    train_last_layers: int,
    dora_rank: int,
    dora_alpha: float,
    dora_scope: str,
    dora_dropout: float,
    device: torch.device,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Instantiate a `SwinusHAM*` model and return `(model, optimizer_param_groups_spec)`."""
    if arch == "ham_chronos3_dora":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from chronos import Chronos3Pipeline

        pipe = Chronos3Pipeline.from_pretrained(hf_repo, local_files_only=True)
        model: nn.Module = SwinusHAMChronos3DoRA(backbone=pipe.model, hor_len=hor_len).to(device)
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        blocks = model.backbone.encoder.block
        n_tot = len(blocks)
        n_dora_end = max(0, n_tot - train_last_layers)
        # Skip blocks 0..1 where raw NaN-masked covariate patches enter T5 attention (prevents bf16 DoRA NaN grads)
        dora_start = min(2, n_dora_end)
        dora_named = _inject_dora_attn(blocks, list(range(dora_start, n_dora_end)), r=dora_rank, alpha=dora_alpha, scope=dora_scope, dropout=dora_dropout) if dora_rank > 0 else []
        bb_named: list[tuple[str, nn.Parameter]] = []
        for idx_b in range(n_dora_end, n_tot):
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

    if arch == "ham_timestral":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from timestral import load_model

        base_ts = load_model(hf_repo, device="cpu", dtype=torch.float32, local_files_only=True)
        model = SwinusHAMTimestral(backbone=base_ts, hor_len=hor_len).to(device)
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
        return model, [
            {"named_params": bb_named, "group_tag": "backbone"},
            {"named_params": head_named, "group_tag": "head"},
        ]

    if arch == "ham_deltanet_v2":
        model = SwinusHAMDeltaNet(
            ctx_len=ctx_len, hor_len=hor_len, d_model=d_model, depth=depth,
            n_heads=n_heads, patch_len=patch_len, chunk_size=chunk_size, drop=drop,
        ).to(device)
        return model, [{"named_params": list(model.named_parameters()), "group_tag": "head"}]

    if arch == "ham_edge":
        model = SwinusHAMEdgeModel(
            ctx_len=ctx_len, hor_len=hor_len, patch_len=patch_len,
            d_model=d_model, depth=depth, n_heads=n_heads, drop=drop,
        ).to(device)
        return model, [{"named_params": list(model.named_parameters()), "group_tag": "head"}]

    raise ValueError(f"Unknown HAM trend arch: {arch}")


def load_ham_teacher_checkpoint(ckpt_path: Path, device: torch.device) -> nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    t_mod, _ = build_ham_trend_model(
        arch=str(ck["arch"]),
        hf_repo=str(cfg.get("hf_repo", "amazon/chronos-3-base")),
        ctx_len=int(cfg["ctx_len"]),
        hor_len=int(cfg["hor_len"]),
        d_model=int(cfg.get("d_model", 256)),
        depth=int(cfg.get("depth", 5)),
        n_heads=int(cfg.get("n_heads", 8)),
        patch_len=int(cfg.get("patch_len", 12)),
        chunk_size=int(cfg.get("chunk_size", 12)),
        drop=0.0,
        train_last_layers=int(cfg.get("train_last_layers", 6)),
        dora_rank=int(cfg.get("dora_rank", 16)),
        dora_alpha=float(cfg.get("dora_alpha", 32.0)),
        dora_scope=str(cfg.get("dora_scope", "attn")),
        dora_dropout=0.0,
        device=device,
    )
    t_mod.load_state_dict(ck["state_dict"], strict=False)
    for p in t_mod.parameters():
        p.requires_grad_(False)
    return t_mod.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--arch", choices=("ham_chronos3_dora", "ham_timestral", "ham_deltanet_v2", "ham_edge"), required=True)
    ap.add_argument("--hf-repo", type=str, default="amazon/chronos-3-large")
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--kd-weight", type=float, default=0.50)
    ap.add_argument("--ctx-len", type=int, default=720)
    ap.add_argument("--origin-ctx-len", type=int, default=0)
    ap.add_argument("--hor-len", type=int, default=180)
    ap.add_argument("--train-stride", type=int, default=24)
    ap.add_argument("--train-max-origins-per-rec", type=int, default=64)
    ap.add_argument("--val-stride", type=int, default=90)
    ap.add_argument("--cuff-interval-steps", type=int, default=90)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--patch-len", type=int, default=12)
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--drop", type=float, default=0.08)
    ap.add_argument("--train-last-layers", type=int, default=6)
    ap.add_argument("--dora-rank", type=int, default=16)
    ap.add_argument("--dora-alpha", type=float, default=32.0)
    ap.add_argument("--dora-scope", choices=("attn", "all"), default="attn")
    ap.add_argument("--dora-dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--eval-every", type=int, default=700)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=6e-4)
    ap.add_argument("--dora-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--anchor-wd", type=float, default=0.10)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="cautious_normuon")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--calib-w", type=float, default=0.06)
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)

    ds_tr = SwinusHAMTrendDataset(
        store_dir=args.store_dir, split="train", ctx_len=args.ctx_len,
        origin_ctx_len=(args.origin_ctx_len or args.ctx_len), hor_len=args.hor_len,
        stride=args.train_stride, max_origins_per_rec=args.train_max_origins_per_rec,
        mode="any_subset", cuff_interval_steps=args.cuff_interval_steps, gate=gate, seed=args.seed,
    )
    w_tr = ds_tr.patient_importance_weights()
    sampler = WeightedRandomSampler(torch.from_numpy(w_tr), num_samples=max(len(ds_tr), args.batch_size * 16), replacement=True)
    loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=3, pin_memory=True, drop_last=True)

    model, specs = build_ham_trend_model(
        arch=args.arch, hf_repo=args.hf_repo, ctx_len=args.ctx_len, hor_len=args.hor_len,
        d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, patch_len=args.patch_len,
        chunk_size=args.chunk_size, drop=args.drop, train_last_layers=args.train_last_layers,
        dora_rank=args.dora_rank, dora_alpha=args.dora_alpha, dora_scope=args.dora_scope,
        dora_dropout=args.dora_dropout, device=device,
    )
    teacher = load_ham_teacher_checkpoint(args.teacher_ckpt, device) if args.teacher_ckpt is not None else None

    lr_map = {"backbone": args.lr, "dora": args.dora_lr, "head": args.head_lr}
    opt_specs = [
        {"named_params": s["named_params"], "lr": lr_map[s["group_tag"]], "group_tag": s["group_tag"]}
        for s in specs if len(s["named_params"]) > 0
    ]
    n_tot = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.model_name}] arch={args.arch} total={n_tot/1e6:.2f}M trainable={n_tr/1e6:.2f}M train_orig={len(ds_tr)} teacher={args.teacher_ckpt}", flush=True)

    opt = build_optimizer(
        opt_specs, optimizer_name=args.optimizer, weight_decay=args.weight_decay,
        muon_lr_mult=args.muon_lr_mult, anchor_wd=(args.anchor_wd if args.arch in ("ham_chronos3_dora", "ham_timestral") else 0.0),
        tag=args.model_name,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    ema_shadow = (
        {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        if args.ema_decay > 0.0 else None
    )

    best_score = float("inf")
    best_comp_bp = float("inf")
    consec_bad = 0
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    history: list[dict[str, Any]] = []
    it = iter(loader)
    t0 = time.monotonic()

    def _next_batch() -> dict[str, Tensor]:
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(loader)
            return next(it)

    for step in range(1, args.steps + 1):
        warm = min(300, max(40, args.steps // 15))
        sc = float(step) / float(warm) if step <= warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc

        model.train()
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        parts_last: dict[str, float] = {}
        ok_step = True

        for _ in range(args.grad_accum):
            b = {k: v.to(device, non_blocking=True) for k, v in _next_batch().items()}
            t_out = None
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    t_out = teacher(b["x24"], b["mod_vec"], b["anchors8"], b["mode_cuff"], b["dt_cuff"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(b["x24"], b["mod_vec"], b["anchors8"], b["mode_cuff"], b["dt_cuff"])
                loss, parts_last = _ham_trend_loss(
                    out, b, calib_w=args.calib_w, teacher_out=t_out,
                    kd_weight=(args.kd_weight if teacher is not None else 0.0),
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
                raise RuntimeError(f"[{args.model_name}] Aborting: {consec_bad} consecutive non-finite steps!")
            continue
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.5)
        if not torch.isfinite(grad_norm):
            bad_names = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()][:4]
            opt.zero_grad(set_to_none=True)
            consec_bad += 1
            print(f"  [{args.model_name}] WARN step={step} non-finite grad_norm skipped (consec={consec_bad}, bad={bad_names})", flush=True)
            if consec_bad >= 30:
                raise RuntimeError(f"[{args.model_name}] Aborting: {consec_bad} consecutive non-finite grad_norm steps (bad={bad_names})!")
            continue
        consec_bad = 0
        opt.step()
        if ema_shadow is not None:
            dec = min(args.ema_decay, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ema_shadow:
                        ema_shadow[n].mul_(dec).add_(p.detach().float(), alpha=1.0 - dec)

        if step % 200 == 0 or step == 1:
            print(
                f"  [{args.model_name}] step={step}/{args.steps} loss={acc_loss:.4f} "
                f"map={parts_last.get('map', 0):.3f} hr={parts_last.get('hr', 0):.3f} "
                f"ecg={parts_last.get('ecg', 0):.3f} ev={parts_last.get('ev', 0):.3f} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            with _use_ema_weights(model, ema_shadow):
                val_res = evaluate_ham_trend(
                    model, args.store_dir, args.ctx_len, (args.origin_ctx_len or args.ctx_len),
                    args.hor_len, args.val_stride, args.cuff_interval_steps,
                    max(8, args.batch_size), device, gate, run_blind_controls=False,
                )
                mi = val_res.get("inv_full", {})
                mc = val_res.get("cuff_ecg", {})
                me = val_res.get("ecg_only", {})
                mb = val_res.get("bp_no_ecg", {})

                comp_bp = 0.60 * float(mi.get("crps", 99.0)) + 0.40 * float(mc.get("crps", 99.0))
                ecg_norm_err = np.nanmean([
                    float(mi.get("ecg_st_mae_mv", np.nan)) / 0.08,
                    float(mi.get("ecg_qrs_mae_ms", np.nan)) / 10.0,
                    float(mi.get("ecg_rmssd_mae_ms", np.nan)) / 15.0,
                    float(mi.get("ecg_ptt_mae_ms", np.nan)) / 18.0,
                ])
                if not np.isfinite(ecg_norm_err):
                    ecg_norm_err = 0.0
                hr_c = float(mi.get("hr_crps", 0.0)) if np.isfinite(mi.get("hr_crps", np.nan)) else 0.0
                ecg_only_m = float(me.get("mae", 12.0)) if np.isfinite(me.get("mae", np.nan)) else 12.0
                comp_ham = comp_bp + 0.06 * hr_c + 0.20 * float(ecg_norm_err) + 0.015 * ecg_only_m

                print(
                    f"  [VAL {args.model_name}@{step}] COMP_BP={comp_bp:.4f} COMP_HAM={comp_ham:.4f} | "
                    f"INV(crps={mi.get('crps'):.4f} mae={mi.get('mae'):.3f} cov90={mi.get('cov90'):.3f} HR={mi.get('hr_mae'):.2f} ST={mi.get('ecg_st_mae_mv'):.4f} QRS={mi.get('ecg_qrs_mae_ms'):.2f} PTT={mi.get('ecg_ptt_mae_ms'):.2f}) | "
                    f"CUFF+ECG(crps={mc.get('crps'):.4f}) | ECG_ONLY(MAP={me.get('mae'):.2f} HR={me.get('hr_mae'):.2f}) | NO_ECG(crps={mb.get('crps'):.4f})",
                    flush=True,
                )
                history.append({"step": step, "comp_bp": round(comp_bp, 4), "comp_ham": round(comp_ham, 4), "val": val_res})
                if comp_ham < best_score:
                    best_score = comp_ham
                    best_comp_bp = comp_bp
                    # Save only trainable weights for huge FMs, full state_dict for scratch/edge!
                    if args.arch in ("ham_chronos3_dora", "ham_timestral"):
                        sd = {k: v.cpu() for k, v in model.state_dict().items() if k in {n for n, p in model.named_parameters() if p.requires_grad} or k.startswith(("boundary_net.", "head."))}
                    else:
                        sd = {k: v.cpu() for k, v in model.state_dict().items()}
                    torch.save(
                        {
                            "model_name": args.model_name,
                            "arch": args.arch,
                            "step": step,
                            "best_comp_bp": best_comp_bp,
                            "best_comp_ham": best_score,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "state_dict": sd,
                        },
                        args.out_dir / f"{args.model_name}_best.pt",
                    )

    # Final full validation + 5 signal-blind controls on BEST checkpoint!
    best_p = args.out_dir / f"{args.model_name}_best.pt"
    best_val_full = None
    onnx_info = None
    if best_p.exists():
        ck = torch.load(best_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=False)
        model.to(device)
        best_val_full = evaluate_ham_trend(
            model, args.store_dir, args.ctx_len, (args.origin_ctx_len or args.ctx_len),
            args.hor_len, args.val_stride, args.cuff_interval_steps,
            max(8, args.batch_size), device, gate, run_blind_controls=True,
        )
        print(f"[{args.model_name}] BEST VAL + 5 BLIND CONTROLS: {json.dumps(best_val_full.get('signal_blind_controls'))}", flush=True)
        if args.export_onnx and isinstance(model, SwinusHAMEdgeModel):
            onnx_info = export_ham_edge_onnx(model, args.out_dir, args.model_name, args.ctx_len)
            print(f"[{args.model_name}] ONNX EXPORT: {json.dumps(onnx_info)}", flush=True)

    rep = {
        "model_name": args.model_name,
        "arch": args.arch,
        "params_total": n_tot,
        "params_trainable": n_tr,
        "best_comp_bp": round(best_comp_bp, 4),
        "best_comp_ham": round(best_score, 4),
        "best_val": best_val_full,
        "onnx": onnx_info,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"metrics_{args.model_name}_val.json").write_text(json.dumps(rep, indent=2) + "\n")
    if not math.isfinite(best_score) or not best_p.exists():
        raise RuntimeError(f"[{args.model_name}] Training produced no valid finite checkpoint (best_comp_ham={best_score})!")
    print(f"[{args.model_name}] DONE best_comp_bp={best_comp_bp:.4f} best_comp_ham={best_score:.4f} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
