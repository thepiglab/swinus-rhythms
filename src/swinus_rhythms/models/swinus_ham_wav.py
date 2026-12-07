"""`Swinus Rhythms HAM-Wav-14L` (`swinus-ham-wav14l-{55m,14m-edge}`):
125 Hz Universal Any-Lead (`12-Lead ECG [I..V6] + PPG + ABP`) Multimodal Waveform Forecaster & Imputer.

Canonical 14-Channel Universal Cardiac Waveform Space (`125 Hz`):
  0..11: Standard 12-Lead ECG `[I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6]`
  12:    PPG (photoplethysmogram)
  13:    ABP (continuous arterial blood pressure waveform, mmHg)

Accepts ANY lead/modality subset (1-lead smartwatch, 2-lead ICU `II+V5`, 6-lead limb, full 12-lead ECG,
with or without PPG, ABP, sparse cuff, and 7 bedside covariates `[HR, SpO2, RESP, EtCO2, Temp, NIBP_MAP, CVP]`)
and ANY context duration (`6s..24s`, right-aligned causal canvas) to jointly forecast future waveforms
with strictly non-crossing quantiles `(q10, q50, q90)`, coherent per-second `[MAP, SBP, DBP, HR]`
(`SBP > MAP > DBP`), AND Einthoven/Goldberger 12-lead biophysics consistency:
  `III = II - I`, `aVR = -0.5*(I + II)`, `aVL = I - 0.5*II`, `aVF = II - 0.5*I`.

100% ONNX opset-17 & pure Rust-WASM compatible (`--export-onnx` for `swinus-ham-wav14l-14m-edge`)!
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, build_optimizer
from swinus_rhythms.schema import (
    ABP_INT16_SCALE_MMHG,
    ECG_INT16_SCALE_MV,
    INT16_MISSING,
    PPG_INT16_SCALE_UNIT,
)
from swinus_rhythms.splits import EvaluationGate

N_WAV_CH = 14
WAV14_NAMES: tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6", "PPG", "ABP",
)
# Mapping from 4-ch ICU wav_125hz_ham [ECG_II, ECG_V5, PPG, ABP] into canonical 14-ch slots:
ICU4_TO_14 = (1, 10, 12, 13)
WAV14_SCALES = (
    *(ECG_INT16_SCALE_MV for _ in range(12)),
    PPG_INT16_SCALE_UNIT,
    ABP_INT16_SCALE_MMHG,
)
Q3_LEVELS = (0.10, 0.50, 0.90)
# Covariate indices inside cov_1hz [30, 10]: 0:MAP, 1:SBP, 2:DBP, 3:HR, 4:SpO2, 5:RESP, 6:EtCO2, 7:Temp, 8:NIBP_MAP, 9:CVP
SLOW_COV_IDX = (3, 4, 5, 6, 7, 8, 9)
SLOW_COV_MU = (78.0, 97.0, 16.0, 35.0, 36.6, 80.0, 8.0)
SLOW_COV_SD = (20.0, 4.0, 6.0, 8.0, 1.2, 20.0, 6.0)


def _estimate_hr_from_ecg_fast(ecg_mv: np.ndarray, fs: int = 125) -> float:
    """Fast causal median R-R heart rate estimate from a short 125 Hz ECG segment."""
    if len(ecg_mv) < fs * 2:
        return 75.0
    v = ecg_mv - float(np.median(ecg_mv))
    # High-pass-ish first diff energy emphasizes QRS spikes
    dv = np.abs(np.diff(v, prepend=v[0]))
    thr = float(np.percentile(dv, 95)) * 0.55
    if thr < 0.02:
        return 75.0
    peaks: list[int] = []
    min_dist = int(0.28 * fs)
    i = 1
    n = len(dv) - 1
    while i < n:
        if dv[i] > thr and dv[i] >= dv[i - 1] and dv[i] >= dv[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
                i += min_dist
                continue
        i += 1
    if len(peaks) < 3:
        return 75.0
    rr = np.diff(peaks) / float(fs)
    rr = rr[(rr >= 0.27) & (rr <= 2.0)]
    if len(rr) < 2:
        return 75.0
    return float(np.clip(60.0 / float(np.median(rr)), 30.0, 220.0))


def _normalize_14ch_causal(
    ctx_raw: np.ndarray,  # [14, ctx_n]
    ctx_obs: np.ndarray,  # [14, ctx_n]
    fut_raw: np.ndarray,  # [14, hor_n]
    fut_obs: np.ndarray,  # [14, hor_n]
    anc_map: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 14-ch normalization that PRESERVES Einthoven & precordial spatial amplitude ratios!

    All 12 ECG leads share ONE causal voltage scale `ecg_sd` (derived strictly from observed context ECG leads),
    while each lead removes its own baseline median. PPG gets its own causal scale; ABP is anchored to `(anc_map, 25 mmHg)`.
    """
    ch_mu = np.zeros(N_WAV_CH, dtype=np.float32)
    ch_sd = np.ones(N_WAV_CH, dtype=np.float32)

    ecg_sds: list[float] = []
    for c in range(12):
        ok = ctx_obs[c] > 0.5
        if int(ok.sum()) >= 50:
            vals = ctx_raw[c, ok]
            ch_mu[c] = float(np.median(vals))
            sd = float(np.std(vals))
            if sd > 0.02:
                ecg_sds.append(sd)
    shared_ecg_sd = float(np.clip(np.median(ecg_sds), 0.12, 5.0)) if ecg_sds else 0.40
    ch_sd[:12] = shared_ecg_sd
    # For masked ECG leads (e.g. 1-lead -> 12-lead synthesis), remove target baseline only?
    # No: keep ch_mu[c]=0.0 (already DC-centered in WFDB clinical ECGs) so zero future leakage!

    # PPG (ch 12)
    ok_ppg = ctx_obs[12] > 0.5
    if int(ok_ppg.sum()) >= 50:
        vp = ctx_raw[12, ok_ppg]
        ch_mu[12] = float(np.median(vp))
        ch_sd[12] = float(np.clip(np.std(vp), 0.08, 6.0))
    else:
        ch_mu[12] = 0.0
        ch_sd[12] = 1.0

    # ABP (ch 13): strictly anchored to causal MAP & 25 mmHg!
    ch_mu[13] = float(anc_map)
    ch_sd[13] = 25.0

    ctx_norm = np.where(ctx_obs > 0.5, (ctx_raw - ch_mu[:, None]) / ch_sd[:, None], 0.0)
    ctx_norm = np.clip(ctx_norm, -8.0, 8.0).astype(np.float32)
    fut_norm = np.where(fut_obs > 0.5, (fut_raw - ch_mu[:, None]) / ch_sd[:, None], 0.0)
    fut_norm = np.clip(fut_norm, -10.0, 10.0).astype(np.float32)
    return ctx_norm, fut_norm, ch_mu, ch_sd


class SwinusHAMWav14LDataset(Dataset):
    """Unified 14-channel (`12-Lead ECG + PPG + ABP`) dataset mixing ICU/OR 4-ch & clinical 12-lead stores."""

    def __init__(
        self,
        wav_ham_dir: Path | None = None,
        wav_12lead_dir: Path | None = None,
        split: str = "train",
        ctx_s: int = 24,
        hor_s: int = 6,
        fs: int = 125,
        eval_mode: str = "random",
        # Eval modes:
        #   ICU (wav_ham_dir):    "icu_all" | "icu_cuff_no_abp" | "icu_ecg_only" | "icu_no_ecg"
        #   12-Lead (12lead_dir): "ecg12_full" | "ecg12_from_1lead_II" | "ecg12_from_2lead_II_V5" | "ecg12_from_6limb"
        #   Train mixed:          "random"
        use_10s_12lead: bool = True,
        use_30s_12lead: bool = True,
        gate: EvaluationGate | None = None,
        seed: int = 2026,
    ):
        (gate or EvaluationGate(test_locked=True)).check_allowed(split)
        self.ctx_s = ctx_s
        self.hor_s = hor_s
        self.fs = fs
        self.ctx_n = ctx_s * fs
        self.hor_n = hor_s * fs
        self.eval_mode = eval_mode
        self.is_train = (split == "train")
        self.seed = seed

        # Load available backing mmaps
        self.icu_wav = self.icu_cov = self.icu_mod = self.icu_pid = None
        self.ecg10_wav = self.ecg10_pid = None
        self.ecg30_wav = self.ecg30_pid = None

        # Unified item table: list of (source_kind, local_idx, pid_global)
        # source_kind: 0=icu_30s, 1=ecg12_10s, 2=ecg12_30s
        items: list[tuple[int, int, int]] = []
        pid_offset = 0

        is_icu_eval = eval_mode.startswith("icu_")
        is_ecg12_eval = eval_mode.startswith("ecg12_")

        if wav_ham_dir is not None and (not is_ecg12_eval) and (wav_ham_dir / f"wav_{split}.npy").exists():
            self.icu_wav = np.load(wav_ham_dir / f"wav_{split}.npy", mmap_mode="r")
            self.icu_cov = np.load(wav_ham_dir / f"cov_{split}.npy", mmap_mode="r")
            self.icu_mod = np.load(wav_ham_dir / f"mod_mask_{split}.npy")
            self.icu_pid = np.load(wav_ham_dir / f"pid_{split}.npy")
            if eval_mode in ("icu_all", "icu_cuff_no_abp", "icu_no_ecg"):
                idxs = np.flatnonzero(((self.icu_mod[:, 0] > 0) | (self.icu_mod[:, 1] > 0)) & (self.icu_mod[:, 3] > 0))
            elif eval_mode == "icu_ecg_only":
                idxs = np.flatnonzero((self.icu_mod[:, 0] > 0) | (self.icu_mod[:, 1] > 0))
            else:
                idxs = np.arange(len(self.icu_wav), dtype=np.int64)
            for i in idxs:
                items.append((0, int(i), pid_offset + int(self.icu_pid[i])))
            pid_offset += int(self.icu_pid.max()) + 1 if len(self.icu_pid) > 0 else 0

        if wav_12lead_dir is not None and (not is_icu_eval):
            p10 = wav_12lead_dir / f"ecg12_10s_{split}.npy"
            if use_10s_12lead and p10.exists():
                self.ecg10_wav = np.load(p10, mmap_mode="r")
                self.ecg10_pid = np.load(wav_12lead_dir / f"pid_10s_{split}.npy")
                n10 = len(self.ecg10_wav)
                # For fast deterministic val, cap 10s eval at 3000 evenly spaced ECGs across all val patients
                if (not self.is_train) and n10 > 3000:
                    idxs = np.linspace(0, n10 - 1, 3000, dtype=np.int64)
                else:
                    idxs = np.arange(n10, dtype=np.int64)
                for i in idxs:
                    items.append((1, int(i), pid_offset + int(self.ecg10_pid[i])))
                pid_offset += int(self.ecg10_pid.max()) + 1 if n10 > 0 else 0

            p30 = wav_12lead_dir / f"ecg12_30s_{split}.npy"
            if use_30s_12lead and p30.exists():
                self.ecg30_wav = np.load(p30, mmap_mode="r")
                self.ecg30_pid = np.load(wav_12lead_dir / f"pid_30s_{split}.npy")
                n30 = len(self.ecg30_wav)
                for i in range(n30):
                    items.append((2, int(i), pid_offset + int(self.ecg30_pid[i])))
                pid_offset += int(self.ecg30_pid.max()) + 1 if n30 > 0 else 0

        self.items = np.asarray(items, dtype=np.int64) if items else np.zeros((0, 3), dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.items))

    def balanced_weights(self, alpha: float = 0.5, icu_frac: float = 0.55) -> np.ndarray:
        """Balance training across ICU/OR multimodal (`55%`) + 10s 12-lead (`30%`) + 30s 12-lead (`15%`) & patients!"""
        N = len(self.items)
        if N == 0:
            return np.zeros(0, dtype=np.float64)
        kinds = self.items[:, 0]
        pids = self.items[:, 2]
        _, inv, cnts = np.unique(pids, return_inverse=True, return_counts=True)
        w_pt = (1.0 / np.maximum(cnts[inv], 1.0)) ** float(alpha)

        # Normalize per source kind to exact target mixture weights
        target_fracs = {0: icu_frac, 1: (1.0 - icu_frac) * 0.68, 2: (1.0 - icu_frac) * 0.32}
        present_kinds = [k for k in (0, 1, 2) if np.any(kinds == k)]
        f_sum = sum(target_fracs[k] for k in present_kinds)
        w = np.zeros(N, dtype=np.float64)
        for k in present_kinds:
            mk = kinds == k
            sub = w_pt[mk].copy()
            if k == 0 and self.icu_mod is not None:
                lidx = self.items[mk, 1]
                mm = self.icu_mod[lidx]
                paired = ((mm[:, 0] > 0) | (mm[:, 1] > 0)) & (mm[:, 3] > 0)
                sub *= np.where(paired, 1.35, 0.85)
            w[mk] = (sub / max(float(sub.sum()), 1e-12)) * (target_fracs[k] / max(f_sum, 1e-12))
        return w / max(float(w.sum()), 1e-12)

    def _mask_12lead_subset(self, ctx_raw: np.ndarray, ctx_obs: np.ndarray, mode: str) -> None:
        """Apply in-place Any-Lead subset masking strictly to 12-lead CONTEXT channels `0..11`."""
        keep: list[int] | None = None
        if mode == "ecg12_full":
            return
        elif mode == "ecg12_from_1lead_II":
            keep = [1]
        elif mode == "ecg12_from_2lead_II_V5":
            keep = [1, 10]
        elif mode == "ecg12_from_6limb":
            keep = [0, 1, 2, 3, 4, 5]
        elif mode == "random":
            r = float(np.random.rand())
            if r < 0.30:
                return  # Full 12-lead
            elif r < 0.50:
                # 1-lead (smartwatch I or telemetry II, or occasional random lead)
                keep = [int(np.random.choice([0, 1, 1, 10]))]
            elif r < 0.70:
                # 2-lead ICU (II+V5 or I+II)
                keep = [1, 10] if float(np.random.rand()) < 0.70 else [0, 1]
            elif r < 0.85:
                # 6-lead limb (KardiaMobile-6L)
                keep = [0, 1, 2, 3, 4, 5]
            else:
                k = int(np.random.randint(1, 11))
                keep = list(np.random.choice(12, size=k, replace=False))
        if keep is not None:
            drop_set = [c for c in range(12) if c not in keep]
            ctx_raw[drop_set, :] = 0.0
            ctx_obs[drop_set, :] = 0.0

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        kind, lidx, pid = int(self.items[idx, 0]), int(self.items[idx, 1]), int(self.items[idx, 2])

        ctx_raw = np.zeros((N_WAV_CH, self.ctx_n), dtype=np.float32)
        ctx_obs = np.zeros((N_WAV_CH, self.ctx_n), dtype=np.float32)
        fut_raw = np.zeros((N_WAV_CH, self.hor_n), dtype=np.float32)
        fut_obs = np.zeros((N_WAV_CH, self.hor_n), dtype=np.float32)

        y_vit = np.zeros((self.hor_s, 4), dtype=np.float32)
        y_vit_m = np.zeros((self.hor_s, 4), dtype=np.float32)
        sc_raw = np.full((len(SLOW_COV_IDX), self.ctx_s), np.nan, dtype=np.float32)

        anc_map, anc_sbp, anc_dbp, anc_hr, has_anc_bp = 82.0, 118.0, 62.0, 75.0, 0.0
        fut_valid_len = self.hor_n

        if kind == 0:
            # ICU/OR/Ambulatory 30s 4-ch [ECG_II, ECG_V5, PPG, ABP] + 10 1Hz covariates
            q4 = np.array(self.icu_wav[lidx], dtype=np.int16)
            cov10 = np.array(self.icu_cov[lidx], dtype=np.float32)

            for ci4, ci14 in enumerate(ICU4_TO_14):
                ok_c = q4[ci4, : self.ctx_n] != INT16_MISSING
                ctx_obs[ci14, ok_c] = 1.0
                ctx_raw[ci14, ok_c] = q4[ci4, : self.ctx_n][ok_c].astype(np.float32) * float(WAV14_SCALES[ci14])
                ok_f = q4[ci4, self.ctx_n : self.ctx_n + self.hor_n] != INT16_MISSING
                fut_obs[ci14, ok_f] = 1.0
                fut_raw[ci14, ok_f] = q4[ci4, self.ctx_n : self.ctx_n + self.hor_n][ok_f].astype(np.float32) * float(WAV14_SCALES[ci14])

            yv = cov10[self.ctx_s : self.ctx_s + self.hor_s, :4]
            y_vit_m = np.isfinite(yv).astype(np.float32)
            y_vit = np.where(np.isfinite(yv), yv, 0.0).astype(np.float32)
            sc_raw = cov10[: self.ctx_s, list(SLOW_COV_IDX)].T.copy()

            def _lf(col: np.ndarray, fb: float) -> tuple[float, float]:
                fin = np.flatnonzero(np.isfinite(col))
                return (float(col[fin[-1]]), 1.0) if len(fin) > 0 else (fb, 0.0)

            anc_map, has_anc_bp = _lf(cov10[: self.ctx_s, 0], 82.0)
            anc_sbp, _ = _lf(cov10[: self.ctx_s, 1], anc_map + 35.0)
            anc_dbp, _ = _lf(cov10[: self.ctx_s, 2], anc_map - 20.0)
            anc_hr, _ = _lf(cov10[: self.ctx_s, 3], 76.0)

            if self.eval_mode == "random" and self.is_train:
                r = float(np.random.rand())
                if r < 0.25:
                    m_icu = "icu_all"
                elif r < 0.55:
                    m_icu = "icu_cuff_no_abp"
                elif r < 0.75:
                    m_icu = "icu_ecg_only"
                elif r < 0.90:
                    m_icu = "icu_no_ecg"
                else:
                    m_icu = "icu_1lead"
            else:
                m_icu = self.eval_mode if self.eval_mode.startswith("icu_") else "icu_all"

            if m_icu == "icu_cuff_no_abp":
                ctx_raw[13, :] = 0.0
                ctx_obs[13, :] = 0.0
                early_m, ok_e = _lf(cov10[:6, 0], anc_map)
                jit = float(np.random.normal(0.0, 1.5)) if self.is_train else 0.0
                anc_map = float(np.clip(early_m + jit, 30.0, 220.0))
                anc_sbp, _ = _lf(cov10[:6, 1], early_m + 35.0)
                anc_dbp, _ = _lf(cov10[:6, 2], early_m - 20.0)
                anc_sbp = max(anc_map + 8.0, anc_sbp + jit)
                anc_dbp = min(anc_map - 6.0, anc_dbp + jit)
                has_anc_bp = ok_e
            elif m_icu == "icu_ecg_only":
                ctx_raw[12:, :] = 0.0
                ctx_obs[12:, :] = 0.0
                if (not self.is_train) or float(np.random.rand()) < 0.65:
                    anc_map, anc_sbp, anc_dbp, has_anc_bp = 82.0, 118.0, 62.0, 0.0
                    sc_raw[5, :] = np.nan  # mask NIBP_MAP too!
            elif m_icu == "icu_no_ecg":
                ctx_raw[:12, :] = 0.0
                ctx_obs[:12, :] = 0.0
            elif m_icu == "icu_1lead":
                ctx_raw[10, :] = 0.0
                ctx_obs[10, :] = 0.0

            # Variable-context left-crop augmentation (8s..24s) so ICU & 10s ECG durations seamlessly share reps!
            if self.is_train and float(np.random.rand()) < 0.25:
                keep_s = int(np.random.randint(8, self.ctx_s))
                drop_n = (self.ctx_s - keep_s) * self.fs
                ctx_raw[:, :drop_n] = 0.0
                ctx_obs[:, :drop_n] = 0.0
                sc_raw[:, : (self.ctx_s - keep_s)] = np.nan

        elif kind == 1:
            # 10s 12-Lead Clinical ECG (PTB-XL CC BY 4.0 + MIMIC-IV-ECG): right-aligned 7.6s -> +2.4s!
            q12 = np.array(self.ecg10_wav[lidx], dtype=np.int16)  # [12, 1250]
            ctx_len_10 = 950   # 7.6s
            hor_len_10 = 300   # 2.4s
            fut_valid_len = hor_len_10
            pad_left = self.ctx_n - ctx_len_10
            for c in range(12):
                ok_c = q12[c, :ctx_len_10] != INT16_MISSING
                ctx_obs[c, pad_left:][ok_c] = 1.0
                ctx_raw[c, pad_left:][ok_c] = q12[c, :ctx_len_10][ok_c].astype(np.float32) * ECG_INT16_SCALE_MV
                ok_f = q12[c, ctx_len_10 : ctx_len_10 + hor_len_10] != INT16_MISSING
                fut_obs[c, :hor_len_10][ok_f] = 1.0
                fut_raw[c, :hor_len_10][ok_f] = q12[c, ctx_len_10 : ctx_len_10 + hor_len_10][ok_f].astype(np.float32) * ECG_INT16_SCALE_MV
            # Fast causal HR estimate from context Lead II (or Lead I)
            ref_c = 1 if ctx_obs[1, pad_left:].mean() > 0.5 else 0
            anc_hr = _estimate_hr_from_ecg_fast(ctx_raw[ref_c, pad_left:], fs=self.fs)
            sc_raw[0, -7:] = anc_hr
            self._mask_12lead_subset(ctx_raw, ctx_obs, self.eval_mode if self.eval_mode.startswith("ecg12_") else "random")

        else:
            # 30s Continuous 12-Lead ECG (INCART / PTB): full 24s -> +6s!
            q12 = np.array(self.ecg30_wav[lidx], dtype=np.int16)  # [12, 3750]
            for c in range(12):
                ok_c = q12[c, : self.ctx_n] != INT16_MISSING
                ctx_obs[c, ok_c] = 1.0
                ctx_raw[c, ok_c] = q12[c, : self.ctx_n][ok_c].astype(np.float32) * ECG_INT16_SCALE_MV
                ok_f = q12[c, self.ctx_n : self.ctx_n + self.hor_n] != INT16_MISSING
                fut_obs[c, ok_f] = 1.0
                fut_raw[c, ok_f] = q12[c, self.ctx_n : self.ctx_n + self.hor_n][ok_f].astype(np.float32) * ECG_INT16_SCALE_MV
            ref_c = 1 if ctx_obs[1].mean() > 0.5 else 0
            anc_hr = _estimate_hr_from_ecg_fast(ctx_raw[ref_c, -1000:], fs=self.fs)
            sc_raw[0, :] = anc_hr
            fut_hr = _estimate_hr_from_ecg_fast(fut_raw[ref_c], fs=self.fs)
            y_vit[:, 3] = fut_hr
            y_vit_m[:, 3] = 1.0
            self._mask_12lead_subset(ctx_raw, ctx_obs, self.eval_mode if self.eval_mode.startswith("ecg12_") else "random")

        # Strictly causal Einthoven-preserving 14-ch normalization
        ctx_norm, fut_norm, ch_mu, ch_sd = _normalize_14ch_causal(ctx_raw, ctx_obs, fut_raw, fut_obs, anc_map)

        # Slow clinical covariates [7, 24] + masks
        sc_obs = np.isfinite(sc_raw).astype(np.float32)
        if self.is_train and float(np.random.rand()) < 0.20:
            drop_k = np.random.rand(len(SLOW_COV_IDX), 1) < 0.35
            sc_obs = np.where(drop_k, 0.0, sc_obs).astype(np.float32)
        mu_v = np.asarray(SLOW_COV_MU, dtype=np.float32)[:, None]
        sd_v = np.asarray(SLOW_COV_SD, dtype=np.float32)[:, None]
        sc_norm = np.where(sc_obs > 0.5, (sc_raw - mu_v) / sd_v, 0.0).clip(-6.0, 6.0).astype(np.float32)

        mod_present = (ctx_obs.mean(axis=1) > 0.05).astype(np.float32)  # [14]
        anc_vec = np.array([anc_map, anc_sbp, anc_dbp, anc_hr, has_anc_bp], dtype=np.float32)

        return {
            "ctx_wav": torch.from_numpy(ctx_norm),           # [14, 3000]
            "ctx_obs": torch.from_numpy(ctx_obs),            # [14, 3000]
            "slow_cov": torch.from_numpy(sc_norm),           # [7, 24]
            "slow_obs": torch.from_numpy(sc_obs),            # [7, 24]
            "mod_present": torch.from_numpy(mod_present),    # [14]
            "anc_vec": torch.from_numpy(anc_vec),            # [5]
            "ch_mu": torch.from_numpy(ch_mu),                # [14]
            "ch_sd": torch.from_numpy(ch_sd),                # [14]
            "fut_wav": torch.from_numpy(fut_norm),           # [14, 750]
            "fut_obs": torch.from_numpy(fut_obs),            # [14, 750]
            "fut_phys": torch.from_numpy(fut_raw),           # [14, 750]
            "fut_valid_len": torch.tensor(fut_valid_len, dtype=torch.long),
            "y_vit": torch.from_numpy(y_vit),                # [6, 4]
            "y_vit_m": torch.from_numpy(y_vit_m),            # [6, 4]
            "pid": torch.tensor(pid, dtype=torch.long),
        }


class HAMTransformerBlock(nn.Module):
    """Pure Pre-LN Multi-Head Attention + GELU FFN (100% ONNX opset-17 & pure Rust-WASM native!)."""

    def __init__(self, d_model: int, n_heads: int, drop: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(drop),
        )

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(self.d_head), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x


class HAMCrossAttnBlock(nn.Module):
    """Pre-LN Cross-Attention + Self-Attention + GELU FFN block (ONNX opset-17 & pure Rust-WASM native)."""

    def __init__(self, d_model: int, n_heads: int, drop: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.self_blk = HAMTransformerBlock(d_model, n_heads, drop=drop)

    def forward(self, x: Tensor, mem: Tensor) -> Tensor:
        B, Tq, D = x.shape
        Tm = mem.shape[1]
        q = self.q_proj(self.ln_q(x)).view(B, Tq, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.kv_proj(self.ln_kv(mem)).chunk(2, dim=-1)
        k = kv[0].view(B, Tm, self.n_heads, self.d_head).transpose(1, 2)
        v = kv[1].view(B, Tm, self.n_heads, self.d_head).transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(self.d_head), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Tq, D)
        x = x + self.drop(self.out_proj(out))
        return self.self_blk(x)


class SwinusHAMWav14LModel(nn.Module):
    """`SwinusHAMWav14L` (`v2`/`v3`): 14-Channel (`12-Lead ECG + PPG + ABP`) Any-Subset Forecaster + Causal Beat-Phase Prior.

    `v3` upgrades the causal prior with:
      1. Per-channel masked mean removal over the tail (removes respiratory baseline wander).
      2. QRS-derivative weighted ECG autocorrelation (`LAG_MIN=38..LAG_MAX=185`, ~40.5..197 bpm).
      3. Parabolic sub-sample RR lag interpolation (`±0.4 ms` beat-period precision) + fractional-sample 2-beat resampling.
      4. 4 strictly causal cardiac-cycle Fourier phase channels `[sin(2πt/L*), cos(2πt/L*), sin(4πt/L*), cos(4πt/L*)] * conf`
         fed into both `prior_stem` and the 125 Hz dilated cross-channel refiner (`ref_in`), giving masked leads
         (`1L/2L/6L -> 12L`) and cuffless ABP exact sub-millisecond cardiac phase conditioning at every sample!

    100% pure standard ops (ONNX opset-17 & pure Rust-WASM `SWW2`/`SWW3` native).
    """

    LAG_MIN_V2: int = 44   # ~170.5 bpm @ 125 Hz
    LAG_MAX_V2: int = 175  # ~42.9 bpm @ 125 Hz
    LAG_MIN_V3: int = 38   # ~197.4 bpm @ 125 Hz
    LAG_MAX_V3: int = 185  # ~40.5 bpm @ 125 Hz
    AC_WIN: int = 280      # 2.24s causal autocorrelation reference window

    def __init__(
        self,
        ctx_n: int = 3000,
        hor_n: int = 750,
        patch_len: int = 25,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 8,
        drop: float = 0.08,
        prior_version: str = "v3",
    ):
        super().__init__()
        if prior_version not in ("v2", "v3"):
            raise ValueError(f"Unsupported prior_version={prior_version!r} (expected 'v2' or 'v3')")
        self.prior_version = prior_version
        self.lag_min = self.LAG_MIN_V3 if prior_version == "v3" else self.LAG_MIN_V2
        self.lag_max = self.LAG_MAX_V3 if prior_version == "v3" else self.LAG_MAX_V2
        self.n_phase_ch = 4 if prior_version == "v3" else 0
        self.ctx_n = ctx_n
        self.hor_n = hor_n
        self.patch_len = patch_len
        self.n_heads = n_heads
        self.n_ctx_p = ctx_n // patch_len  # 120 patches (24s @ 200ms)
        self.n_hor_p = hor_n // patch_len  # 30 patches (6s @ 200ms)
        self.hor_s = hor_n // 125

        # Precomputed lag index table [n_lags, 280] inside the causal tail (ONNX Gather-native!)
        tail_len = self.AC_WIN + self.lag_max
        lags = torch.arange(self.lag_min, self.lag_max + 1, dtype=torch.long)
        t_ref = torch.arange(tail_len - self.AC_WIN, tail_len, dtype=torch.long)
        lag_idx = t_ref.unsqueeze(0) - lags.unsqueeze(1)
        self.register_buffer("ac_lags", lags)
        self.register_buffer("ac_lag_idx", lag_idx)
        ac_w = torch.ones(N_WAV_CH, dtype=torch.float32)
        ac_w[12] = 0.8
        ac_w[13] = 1.2
        self.register_buffer("ac_ch_sqrt_w", torch.sqrt(ac_w).view(1, N_WAV_CH, 1))
        self.register_buffer("t_hor_grid", torch.arange(hor_n, dtype=torch.long).view(1, hor_n))
        self.register_buffer("t_hor_grid_f", torch.arange(hor_n, dtype=torch.float32).view(1, hor_n))

        # Multi-scale causal 125 Hz stem over 14 waveforms + 14 obs masks = 28 channels
        c_stem = 48
        self.stem_c5 = nn.Conv1d(2 * N_WAV_CH, c_stem, kernel_size=5)
        self.stem_c11 = nn.Conv1d(2 * N_WAV_CH, c_stem, kernel_size=11)
        self.stem_ln = nn.LayerNorm(2 * c_stem)
        self.stem_stride = nn.Conv1d(2 * c_stem, d_model, kernel_size=patch_len, stride=patch_len)

        # Slow covariates (14) + 14-bit channel presence + 5 anchor meta + 2 causal beat meta = 35
        self.cov_proj = nn.Linear(14 + N_WAV_CH + 7, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_ctx_p, d_model) * 0.02)
        self.enc_blocks = nn.ModuleList([HAMTransformerBlock(d_model, n_heads, drop=drop) for _ in range(depth)])
        self.enc_norm = nn.LayerNorm(d_model)

        # Phase-locked future prior patch encoder + 2-layer interleaved Cross+Self Decoder!
        self.prior_stem = nn.Conv1d(2 * N_WAV_CH + self.n_phase_ch, d_model, kernel_size=patch_len, stride=patch_len)
        self.fut_queries = nn.Parameter(torch.randn(1, self.n_hor_p, d_model) * 0.02)
        self.dec_xblocks = nn.ModuleList([HAMCrossAttnBlock(d_model, n_heads, drop=drop) for _ in range(2)])
        self.dec_blocks = nn.ModuleList([HAMTransformerBlock(d_model, n_heads, drop=drop) for _ in range(max(1, depth // 4))])
        self.dec_norm = nn.LayerNorm(d_model)

        # Joint 14-channel waveform head + 110-sample dilated phase-locked cross-channel refiner!
        self.wav_patch_head = nn.Linear(d_model, N_WAV_CH * patch_len * 3)
        c_ref = 96
        self.ref_in = nn.Conv1d(N_WAV_CH * 5 + self.n_phase_ch, c_ref, kernel_size=7, padding=3)
        self.ref_d3 = nn.Conv1d(c_ref, c_ref, kernel_size=7, padding=9, dilation=3)
        self.ref_d9 = nn.Conv1d(c_ref, c_ref, kernel_size=7, padding=27, dilation=9)
        self.ref_out = nn.Conv1d(c_ref, N_WAV_CH * 3, kernel_size=5, padding=2)
        nn.init.zeros_(self.ref_out.weight)
        nn.init.zeros_(self.ref_out.bias)

        # Learnable horizon-and-periodicity-gated causal periodic skip on observed channels!
        self.prior_gate_t = nn.Parameter(torch.linspace(0.5, -0.5, hor_n).view(1, 1, hor_n).repeat(1, N_WAV_CH, 1))
        self.prior_gate_conf = nn.Parameter(torch.full((1, N_WAV_CH, 1), 1.2))

        # Coherent per-second vitals: MAP (q10, q50, q90), log_up, log_dn, HR (q10, q50, q90)
        self.vit_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 8),
        )
        nn.init.zeros_(self.vit_head[-1].weight)
        nn.init.zeros_(self.vit_head[-1].bias)

    @torch.no_grad()
    def causal_beat_extrapolate(self, ctx_wav: Tensor, ctx_obs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Strictly causal autocorrelation beat-period estimation + periodic template continuation.

        Returns:
          prior_wav:   [B, 14, hor_n] (periodic continuation on observed channels, 0 on masked channels)
          prior_valid: [B, 14]        (1 where observed channel has valid periodic template, else 0)
          beat_meta:   [B, 2]         ([(L* - 100)/40, conf])
          phase_feat:  [B, n_phase_ch, hor_n] (4 causal Fourier harmonics in v3, 0-ch in v2)
        """
        B, C, T = ctx_wav.shape
        tail_len = self.AC_WIN + self.lag_max
        cw = ctx_wav.float()
        co = ctx_obs.float()
        raw_tail = cw[:, :, T - tail_len :]
        mask_tail = co[:, :, T - tail_len :]

        if self.prior_version == "v3":
            # 1. Per-channel masked mean removal over tail (kills respiratory baseline wander!)
            cnt = mask_tail.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mu = (raw_tail * mask_tail).sum(dim=-1, keepdim=True) / cnt
            sig = (raw_tail - mu) * mask_tail
            # 2. QRS-derivative emphasis on ECG leads 0..11 (keeps PPG/ABP smooth morphology intact)
            dsig_ecg = torch.cat(
                [
                    torch.zeros_like(sig[:, :12, :1]),
                    (sig[:, :12, 1:] - sig[:, :12, :-1]) * mask_tail[:, :12, 1:] * mask_tail[:, :12, :-1],
                ],
                dim=-1,
            )
            sig_ac = torch.cat([0.45 * sig[:, :12, :] + 1.50 * dsig_ecg, sig[:, 12:, :]], dim=1)
            tail = sig_ac * self.ac_ch_sqrt_w
        else:
            tail = raw_tail * mask_tail * self.ac_ch_sqrt_w

        ref = tail[:, :, tail_len - self.AC_WIN :]  # [B, 14, 280]
        ref_e = (ref * ref).sum(dim=(1, 2))  # [B]

        # Gather all lagged windows in one ONNX-native index op: [B, 14, n_lags, 280]
        shf = tail[:, :, self.ac_lag_idx]
        dot = (shf * ref.unsqueeze(2)).sum(dim=(1, 3))  # [B, n_lags]
        shf_e = (shf * shf).sum(dim=(1, 3))  # [B, n_lags]
        denom = torch.sqrt(ref_e.unsqueeze(1) * shf_e).clamp_min(1e-5)
        r_ac = dot / denom  # [B, n_lags]

        # Tiny fundamental-period tie-breaker so R(RR) == R(2*RR) picks true 1-beat period RR!
        r_eff = r_ac - 0.0005 * (self.ac_lags.float().unsqueeze(0) - float(self.lag_min))
        best_i = torch.argmax(r_eff, dim=-1)  # [B]
        best_lag = self.ac_lags[best_i]  # [B]
        conf = torch.gather(r_ac, 1, best_i.unsqueeze(1)).squeeze(1).clamp(0.0, 1.0)
        # Zero out confidence if tail energy is essentially flat/zero (e.g., zero/prior_only control!)
        conf = torch.where(ref_e > 1e-2, conf, torch.zeros_like(conf))

        ch_tail_ok = (co[:, :, T - 350 :].mean(dim=-1) > 0.50).float()  # [B, 14]
        conf_ok = (conf > 0.12).float()
        prior_valid = ch_tail_ok * conf_ok.unsqueeze(1)

        if self.prior_version == "v3":
            # 3. Parabolic sub-sample peak interpolation for ±0.4 ms RR precision!
            n_l = self.ac_lags.shape[0]
            im = (best_i - 1).clamp(0, n_l - 1)
            ip = (best_i + 1).clamp(0, n_l - 1)
            rm = torch.gather(r_ac, 1, im.unsqueeze(1)).squeeze(1)
            r0 = torch.gather(r_ac, 1, best_i.unsqueeze(1)).squeeze(1)
            rp = torch.gather(r_ac, 1, ip.unsqueeze(1)).squeeze(1)
            p_den = rm - 2.0 * r0 + rp
            interior = (best_i > 0) & (best_i < (n_l - 1)) & (p_den < -1e-6)
            delta = torch.where(interior, 0.5 * (rm - rp) / p_den.clamp_max(-1e-6), torch.zeros_like(r0)).clamp(-0.5, 0.5)
            L_f = (best_lag.float() + delta).unsqueeze(1)  # [B, 1]

            # 4. Fractional-sample linear 2-beat (0.70 / 0.30) template continuation
            phase_f = self.t_hor_grid_f - torch.floor(self.t_hor_grid_f / L_f) * L_f  # [B, hor_n]
            max_pos = float(T - 1) - 1e-4

            def _gather_frac(k_beat: float) -> tuple[Tensor, Tensor]:
                pos = (float(T) - k_beat * L_f + phase_f).clamp(0.0, max_pos)
                i0 = torch.floor(pos).long()
                i1 = (i0 + 1).clamp_max(T - 1)
                frac = (pos - i0.float()).unsqueeze(1)
                i0e = i0.unsqueeze(1).expand(B, C, self.hor_n)
                i1e = i1.unsqueeze(1).expand(B, C, self.hor_n)
                v = (1.0 - frac) * torch.gather(cw, 2, i0e) + frac * torch.gather(cw, 2, i1e)
                m = torch.gather(co, 2, i0e) * torch.gather(co, 2, i1e)
                return v, m

            v1, m1 = _gather_frac(1.0)
            v2, m2 = _gather_frac(2.0)
            num = 0.70 * v1 * m1 + 0.30 * v2 * m2
            den = 0.70 * m1 + 0.30 * m2
            prior_wav = torch.where(den > 0.10, num / den.clamp_min(1e-5), torch.zeros_like(num)) * prior_valid.unsqueeze(-1)

            # 5. Strictly causal 4-channel cardiac-cycle Fourier phase harmonics (zeroed when conf <= 0.12!)
            ang = (2.0 * math.pi) * (self.t_hor_grid_f / L_f)  # [B, hor_n]
            c_scale = (conf * conf_ok).view(B, 1, 1)
            phase_feat = torch.stack([torch.sin(ang), torch.cos(ang), torch.sin(2.0 * ang), torch.cos(2.0 * ang)], dim=1) * c_scale
            beat_meta = torch.stack([(L_f.squeeze(1) - 100.0) / 40.0, conf], dim=-1)
        else:
            # v2 integer-lag 3-beat continuation (0.55 / 0.30 / 0.15)
            L_b = best_lag.unsqueeze(1)
            phase = torch.remainder(self.t_hor_grid, L_b)
            idx1 = (T - L_b + phase).clamp(0, T - 1).unsqueeze(1).expand(B, C, self.hor_n)
            idx2 = (T - 2 * L_b + phase).clamp(0, T - 1).unsqueeze(1).expand(B, C, self.hor_n)
            idx3 = (T - 3 * L_b + phase).clamp(0, T - 1).unsqueeze(1).expand(B, C, self.hor_n)
            v1, m1 = torch.gather(cw, 2, idx1), torch.gather(co, 2, idx1)
            v2, m2 = torch.gather(cw, 2, idx2), torch.gather(co, 2, idx2)
            v3, m3 = torch.gather(cw, 2, idx3), torch.gather(co, 2, idx3)
            num = 0.55 * v1 * m1 + 0.30 * v2 * m2 + 0.15 * v3 * m3
            den = 0.55 * m1 + 0.30 * m2 + 0.15 * m3
            prior_wav = torch.where(den > 0.10, num / den.clamp_min(1e-5), torch.zeros_like(num)) * prior_valid.unsqueeze(-1)
            phase_feat = torch.zeros((B, 0, self.hor_n), device=ctx_wav.device, dtype=torch.float32)
            beat_meta = torch.stack([(best_lag.float() - 100.0) / 40.0, conf], dim=-1)

        return (
            prior_wav.to(ctx_wav.dtype),
            prior_valid.to(ctx_wav.dtype),
            beat_meta.to(ctx_wav.dtype),
            phase_feat.to(ctx_wav.dtype),
        )

    def forward_onnx_tensors(
        self,
        ctx_wav: Tensor,      # [B, 14, 3000]
        ctx_obs: Tensor,      # [B, 14, 3000]
        slow_cov: Tensor,     # [B, 7, 24]
        slow_obs: Tensor,     # [B, 7, 24]
        mod_present: Tensor,  # [B, 14]
        anc_vec: Tensor,      # [B, 5]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        B = ctx_wav.shape[0]
        prior_wav, prior_valid, beat_meta, phase_feat = self.causal_beat_extrapolate(ctx_wav, ctx_obs)

        x_in = torch.cat([ctx_wav, ctx_obs], dim=1)  # [B, 28, 3000]
        h5 = F.gelu(self.stem_c5(F.pad(x_in, (4, 0))))
        h11 = F.gelu(self.stem_c11(F.pad(x_in, (10, 0))))
        hs = self.stem_ln(torch.cat([h5, h11], dim=1).transpose(1, 2)).transpose(1, 2)
        tok = self.stem_stride(hs).transpose(1, 2)  # [B, 120, D]

        sc_cat = torch.cat([slow_cov, slow_obs], dim=1)
        sc_rep = sc_cat.unsqueeze(-1).expand(B, 14, self.ctx_n // 125, 5).reshape(B, 14, self.n_ctx_p).transpose(1, 2)
        anc_norm = torch.stack([
            (anc_vec[:, 0] - 80.0) / 25.0,
            (anc_vec[:, 1] - 120.0) / 30.0,
            (anc_vec[:, 2] - 65.0) / 20.0,
            (anc_vec[:, 3] - 75.0) / 20.0,
            anc_vec[:, 4],
        ], dim=-1)
        meta_p = torch.cat([mod_present, anc_norm, beat_meta], dim=-1).unsqueeze(1).expand(B, self.n_ctx_p, -1)
        tok = tok + self.cov_proj(torch.cat([sc_rep, meta_p], dim=-1)) + self.pos_emb

        for blk in self.enc_blocks:
            tok = blk(tok)
        mem = self.enc_norm(tok)

        # Phase-locked future patch queries: learned query + boundary token + causal beat-prior (+ Fourier phase in v3)!
        pv_exp = prior_valid.unsqueeze(-1).expand(B, N_WAV_CH, self.hor_n)
        prior_in = torch.cat([prior_wav, pv_exp, phase_feat], dim=1) if self.n_phase_ch > 0 else torch.cat([prior_wav, pv_exp], dim=1)
        prior_tok = self.prior_stem(prior_in).transpose(1, 2)  # [B, 30, D]
        h_dec = self.fut_queries.expand(B, -1, -1) + mem[:, -1:, :] + prior_tok
        for xblk in self.dec_xblocks:
            h_dec = xblk(h_dec, mem)
        for blk in self.dec_blocks:
            h_dec = blk(h_dec)
        h_dec = self.dec_norm(h_dec)

        # Seam-free 14-channel 125 Hz future waveforms with sample-level dilated cross-channel refiner!
        wp = self.wav_patch_head(h_dec).view(B, self.n_hor_p, N_WAV_CH * 3, self.patch_len)
        w_coarse = wp.permute(0, 2, 1, 3).reshape(B, N_WAV_CH * 3, self.hor_n)
        ref_cat = torch.cat([w_coarse, prior_wav, pv_exp, phase_feat], dim=1) if self.n_phase_ch > 0 else torch.cat([w_coarse, prior_wav, pv_exp], dim=1)
        hr = F.gelu(self.ref_in(ref_cat))
        hr = hr + F.gelu(self.ref_d3(hr))
        hr = hr + F.gelu(self.ref_d9(hr))
        w_raw = w_coarse + self.ref_out(hr)

        w3 = w_raw.view(B, N_WAV_CH, 3, self.hor_n).permute(0, 1, 3, 2)
        gate = torch.sigmoid(self.prior_gate_t + self.prior_gate_conf * (beat_meta[:, 1:2].unsqueeze(-1) - 0.5)) * pv_exp
        med = gate * prior_wav + w3[:, :, :, 1]
        lo = med - F.softplus(w3[:, :, :, 0] - 1.0)
        hi = med + F.softplus(w3[:, :, :, 2] - 1.0)
        fut_wav_q3 = torch.stack([lo, med, hi], dim=-1)

        # Coherent per-second vitals
        h_sec = h_dec.view(B, self.hor_s, 5, -1).mean(dim=2)
        vh = self.vit_head(h_sec)
        anc_map = anc_vec[:, 0:1]
        anc_up = torch.log((anc_vec[:, 1:2] - anc_map).clamp(10.0, 120.0))
        anc_dn = torch.log((anc_map - anc_vec[:, 2:3]).clamp(8.0, 80.0))
        anc_hr = anc_vec[:, 3:4].clamp(30.0, 220.0)

        map_med = anc_map + vh[:, :, 1] * 15.0
        map_q3 = torch.stack([
            map_med - F.softplus(vh[:, :, 0]) * 8.0,
            map_med,
            map_med + F.softplus(vh[:, :, 2]) * 8.0,
        ], dim=-1)
        sbp_med = map_med + torch.exp((anc_up + vh[:, :, 3] * 0.4).clamp(math.log(5.0), math.log(160.0)))
        dbp_med = map_med - torch.exp((anc_dn + vh[:, :, 4] * 0.4).clamp(math.log(4.0), math.log(100.0)))
        hr_med = (anc_hr + vh[:, :, 6] * 15.0).clamp(25.0, 240.0)
        hr_q3 = torch.stack([
            (hr_med - F.softplus(vh[:, :, 5]) * 6.0).clamp(20.0, 240.0),
            hr_med,
            (hr_med + F.softplus(vh[:, :, 7]) * 6.0).clamp(25.0, 260.0),
        ], dim=-1)
        return fut_wav_q3, map_q3, sbp_med, dbp_med, hr_q3

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        wq3, mq3, sbp, dbp, hrq3 = self.forward_onnx_tensors(
            batch["ctx_wav"], batch["ctx_obs"], batch["slow_cov"], batch["slow_obs"],
            batch["mod_present"], batch["anc_vec"],
        )
        return {"fut_wav_q3": wq3, "map_q3": mq3, "sbp_med": sbp, "dbp_med": dbp, "hr_q3": hrq3}


def _masked_pearson_loss(pred: Tensor, tgt: Tensor, mask: Tensor, ch_w: Tensor) -> Tensor:
    """Direct 1 - Pearson r loss over all channels with >= 150 valid samples (kills L1 flatline collapse!)."""
    cnt = mask.sum(dim=-1)  # [B, C]
    ok = (cnt >= 150.0).float() * ch_w.squeeze(-1)  # [B, C]
    if ok.sum() < 1e-6:
        return torch.zeros((), device=pred.device, dtype=torch.float32)
    denom = cnt.clamp_min(1.0).unsqueeze(-1)
    pm = (pred * mask).sum(dim=-1, keepdim=True) / denom
    tm = (tgt * mask).sum(dim=-1, keepdim=True) / denom
    pd = (pred - pm) * mask
    td = (tgt - tm) * mask
    pn = torch.sqrt((pd * pd).sum(dim=-1) + 1e-4)
    tn = torch.sqrt((td * td).sum(dim=-1) + 1e-4)
    r = (pd * td).sum(dim=-1) / (pn * tn)
    return ((1.0 - r.clamp(-1.0, 1.0)) * ok).sum() / ok.sum().clamp_min(1.0)


def _ham_wav14_loss(
    out: dict[str, Tensor],
    batch: dict[str, Tensor],
    teacher_out: dict[str, Tensor] | None = None,
    kd_weight: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    wq3 = out["fut_wav_q3"].float()   # [B, 14, 750, 3]
    y = batch["fut_wav"].float()      # [B, 14, 750]
    m = batch["fut_obs"].float()      # [B, 14, 750]
    B, C, H = y.shape
    q = torch.tensor(Q3_LEVELS, device=wq3.device, dtype=torch.float32).view(1, 1, 1, 3)

    # Near-horizon exponential phase weight (2.0x on crisp 0..2s beats -> 0.5x on 4..6s HRV-drifted tail)
    w_t = (0.50 + 1.50 * torch.exp(-torch.arange(H, device=wq3.device, dtype=torch.float32) / 250.0)).view(1, 1, H)
    ch_w = torch.full((1, N_WAV_CH, 1), 1.15, device=wq3.device, dtype=torch.float32)
    ch_w[:, 12, :] = 1.4   # PPG
    ch_w[:, 13, :] = 2.4   # ABP (clinical priority!)
    wm = m * ch_w * w_t

    # 1. Near-horizon weighted pinball quantile loss on all observed future channels
    err = y.unsqueeze(-1) - wq3
    l_pin = (torch.maximum(q * err, (q - 1.0) * err).mean(dim=-1) * wm).sum() / wm.sum().clamp_min(1.0)

    # 2. Multi-horizon direct Pearson correlation loss (65% crisp 0..2s + 35% full horizon -> kills flatline!)
    q50 = wq3[:, :, :, 1]
    l_corr_near = _masked_pearson_loss(q50[:, :, :250], y[:, :, :250], m[:, :, :250], ch_w)
    l_corr_full = _masked_pearson_loss(q50, y, m, ch_w)
    l_corr = 0.65 * l_corr_near + 0.35 * l_corr_full

    # 3. Multi-scale phase-tolerant peak/trough envelope loss (rewards crisp QRS & ABP peaks even with +/-30ms HRV jitter!)
    env_terms = []
    for k_sz in (7, 15):
        pad = k_sz // 2
        m_pool = (F.avg_pool1d(m, k_sz, stride=1, padding=pad) > 0.85).float() * ch_w
        if m_pool.sum() > 1.0:
            p_hi = F.max_pool1d(q50, k_sz, stride=1, padding=pad)
            y_hi = F.max_pool1d(y, k_sz, stride=1, padding=pad)
            p_lo = F.max_pool1d(-q50, k_sz, stride=1, padding=pad)
            y_lo = F.max_pool1d(-y, k_sz, stride=1, padding=pad)
            e_k = 0.5 * (F.smooth_l1_loss(p_hi, y_hi, beta=0.25, reduction="none") + F.smooth_l1_loss(p_lo, y_lo, beta=0.25, reduction="none"))
            env_terms.append((e_k * m_pool).sum() / m_pool.sum().clamp_min(1.0))
    l_env = (sum(env_terms) / len(env_terms)) if env_terms else torch.zeros((), device=wq3.device)

    # 4. Balanced near-horizon first-derivative sharpness loss
    dm = wm[:, :, 1:] * (m[:, :, :-1] > 0.5).float()
    l_deriv = (F.smooth_l1_loss(q50[:, :, 1:] - q50[:, :, :-1], y[:, :, 1:] - y[:, :, :-1], beta=0.25, reduction="none") * dm).sum() / dm.sum().clamp_min(1.0)

    # 5. Spectral magnitude loss over BOTH active 2.4s prefix ([:300], covers 10s ECGs!) AND full 6s ([:750])
    spec_terms = []
    for L_seg in (300, 750):
        ms = m[:, :, :L_seg]
        ch_ok = (ms.mean(dim=-1) > 0.85).float()
        if ch_ok.sum() > 0:
            pf = torch.fft.rfft(q50[:, :, :L_seg] * ms, dim=-1).abs()
            tf = torch.fft.rfft(y[:, :, :L_seg] * ms, dim=-1).abs()
            spec_terms.append((F.l1_loss(torch.log1p(pf), torch.log1p(tf), reduction="none").mean(dim=-1) * ch_ok).sum() / ch_ok.sum().clamp_min(1.0))
    l_spec = (sum(spec_terms) / len(spec_terms)) if spec_terms else torch.zeros((), device=wq3.device)

    # 6. Einthoven & Goldberger Exact 12-Lead Physics Consistency Loss on predicted medians!
    l_einth = 0.25 * (
        F.smooth_l1_loss(q50[:, 2], q50[:, 1] - q50[:, 0], beta=0.20)
        + F.smooth_l1_loss(q50[:, 3], -0.5 * (q50[:, 0] + q50[:, 1]), beta=0.20)
        + F.smooth_l1_loss(q50[:, 4], q50[:, 0] - 0.5 * q50[:, 1], beta=0.20)
        + F.smooth_l1_loss(q50[:, 5], q50[:, 1] - 0.5 * q50[:, 0], beta=0.20)
    )

    # 7. Coherent 1 Hz vital losses (MAP, SBP, DBP, HR)
    yv = batch["y_vit"].float()
    ym = batch["y_vit_m"].float()
    qv = torch.tensor(Q3_LEVELS, device=wq3.device, dtype=torch.float32).view(1, 1, 3)
    em = yv[:, :, 0:1] - out["map_q3"].float()
    l_map = (torch.maximum(qv * em, (qv - 1.0) * em).mean(dim=-1) * ym[:, :, 0]).sum() / ym[:, :, 0].sum().clamp_min(1.0)
    l_sbp = (F.smooth_l1_loss(out["sbp_med"].float(), yv[:, :, 1], beta=2.0, reduction="none") * ym[:, :, 1]).sum() / ym[:, :, 1].sum().clamp_min(1.0)
    l_dbp = (F.smooth_l1_loss(out["dbp_med"].float(), yv[:, :, 2], beta=2.0, reduction="none") * ym[:, :, 2]).sum() / ym[:, :, 2].sum().clamp_min(1.0)
    eh = yv[:, :, 3:4] - out["hr_q3"].float()
    l_hr = (torch.maximum(qv * eh, (qv - 1.0) * eh).mean(dim=-1) * ym[:, :, 3]).sum() / ym[:, :, 3].sum().clamp_min(1.0)

    total = (
        l_pin
        + 0.55 * l_corr
        + 0.25 * l_env
        + 0.15 * l_deriv
        + 0.25 * l_spec
        + 0.12 * l_einth
        + 0.08 * (l_map + 0.4 * l_sbp + 0.4 * l_dbp + 0.5 * l_hr)
    )

    if teacher_out is not None and kd_weight > 0.0:
        with torch.no_grad():
            tw = teacher_out["fut_wav_q3"].float()
            tm = teacher_out["map_q3"].float()
            ts = teacher_out["sbp_med"].float()
            td = teacher_out["dbp_med"].float()
            th = teacher_out["hr_q3"].float()
        kd_w = (F.smooth_l1_loss(wq3, tw, beta=0.25, reduction="none").mean(dim=-1) * w_t).mean()
        kd_v = 0.08 * (
            F.smooth_l1_loss(out["map_q3"].float(), tm, beta=2.0)
            + 0.4 * F.smooth_l1_loss(out["sbp_med"].float(), ts, beta=2.0)
            + 0.4 * F.smooth_l1_loss(out["dbp_med"].float(), td, beta=2.0)
            + 0.5 * F.smooth_l1_loss(out["hr_q3"].float(), th, beta=2.0)
        )
        total = (1.0 - kd_weight) * total + kd_weight * (kd_w + kd_v)

    return total, {
        "pin": float(l_pin.item()), "corr": float(l_corr.item()), "env": float(l_env.item()),
        "spec": float(l_spec.item()), "einth": float(l_einth.item()), "map": float(l_map.item()),
    }


@torch.no_grad()
def evaluate_ham_wav14(
    model: SwinusHAMWav14LModel,
    wav_ham_dir: Path | None,
    wav_12lead_dir: Path | None,
    batch_size: int,
    device: torch.device,
    gate: EvaluationGate,
    run_blind_controls: bool = False,
) -> dict[str, Any]:
    model.eval()
    results: dict[str, Any] = {}
    modes = [
        "icu_all", "icu_cuff_no_abp", "icu_ecg_only", "icu_no_ecg",
        "ecg12_full", "ecg12_from_1lead_II", "ecg12_from_2lead_II_V5", "ecg12_from_6limb",
    ]

    for mode in modes:
        ds = SwinusHAMWav14LDataset(
            wav_ham_dir=wav_ham_dir, wav_12lead_dir=wav_12lead_dir,
            split="val", eval_mode=mode, gate=gate,
        )
        if len(ds) == 0:
            continue
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=3, pin_memory=True)

        def _run_pass(control: str = "real") -> dict[str, float]:
            lead_r: list[list[np.ndarray]] = [[] for _ in range(12)]
            lead_r2s: list[list[np.ndarray]] = [[] for _ in range(12)]
            lead_mae_mv: list[list[np.ndarray]] = [[] for _ in range(12)]
            einth_mv, ppg_r, abp_r, abp_r2s, abp_mae = [], [], [], [], []
            map_mae, sbp_mae, dbp_mae, hr_mae, cov80 = [], [], [], [], []

            for batch in loader:
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                if control == "noise":
                    b["ctx_wav"] = torch.randn_like(b["ctx_wav"])
                elif control == "zero":
                    b["ctx_wav"] = torch.zeros_like(b["ctx_wav"])
                elif control == "mismatch":
                    b["ctx_wav"] = torch.roll(b["ctx_wav"], shifts=1, dims=0)
                    b["ctx_obs"] = torch.roll(b["ctx_obs"], shifts=1, dims=0)
                elif control == "shuffled":
                    perm = torch.randperm(b["ctx_wav"].shape[-1], device=device)
                    b["ctx_wav"] = b["ctx_wav"][:, :, perm]
                elif control == "prior_only":
                    b["ctx_wav"] = torch.zeros_like(b["ctx_wav"])
                    b["ctx_obs"] = torch.zeros_like(b["ctx_obs"])

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(b)
                wq3 = out["fut_wav_q3"].float()  # [B, 14, 750, 3]
                q50 = wq3[:, :, :, 1]
                y = b["fut_wav"].float()
                m = b["fut_obs"].float()
                ch_mu = b["ch_mu"].float()
                ch_sd = b["ch_sd"].float()
                f_phys = b["fut_phys"].float()

                # Per-lead ECG r, physical mV MAE, and cov80 over valid future steps (works for BOTH 2.4s & 6s!)
                for c in range(12):
                    valid_n = m[:, c].sum(dim=-1)
                    ok_c = valid_n >= 200.0
                    if ok_c.any():
                        mc = m[ok_c, c]
                        cnt = mc.sum(dim=-1, keepdim=True).clamp_min(1.0)
                        pc = q50[ok_c, c]
                        yc = y[ok_c, c]
                        pm = (pc * mc).sum(dim=-1, keepdim=True) / cnt
                        ym_c = (yc * mc).sum(dim=-1, keepdim=True) / cnt
                        pd = (pc - pm) * mc
                        yd = (yc - ym_c) * mc
                        corr = (pd * yd).sum(dim=-1) / (pd.norm(dim=-1) * yd.norm(dim=-1)).clamp_min(1e-6)
                        lead_r[c].append(corr.cpu().numpy())
                        # Crisp 2.0s near-term beat correlation ([:250])
                        mc2 = mc[:, :250]
                        cnt2 = mc2.sum(dim=-1, keepdim=True).clamp_min(1.0)
                        pd2 = (pc[:, :250] - (pc[:, :250] * mc2).sum(dim=-1, keepdim=True) / cnt2) * mc2
                        yd2 = (yc[:, :250] - (yc[:, :250] * mc2).sum(dim=-1, keepdim=True) / cnt2) * mc2
                        corr2 = (pd2 * yd2).sum(dim=-1) / (pd2.norm(dim=-1) * yd2.norm(dim=-1)).clamp_min(1e-6)
                        lead_r2s[c].append(corr2.cpu().numpy())
                        # Physical mV MAE
                        p_mv = pc * ch_sd[ok_c, c : c + 1] + ch_mu[ok_c, c : c + 1]
                        mae_c = ((p_mv - f_phys[ok_c, c]).abs() * mc).sum(dim=-1) / cnt.squeeze(-1)
                        lead_mae_mv[c].append(mae_c.cpu().numpy())
                        if c == 1:
                            in80 = (((yc >= wq3[ok_c, c, :, 0]) & (yc <= wq3[ok_c, c, :, 2])).float() * mc).sum(dim=-1) / cnt.squeeze(-1)
                            cov80.append(in80.cpu().numpy())

                # Einthoven residual error in physical mV (on predicted 12-lead medians!)
                p_mv_6 = q50[:, :6, :300] * ch_sd[:, :6, None]
                e_res = (
                    (p_mv_6[:, 2] - (p_mv_6[:, 1] - p_mv_6[:, 0])).abs()
                    + (p_mv_6[:, 3] + 0.5 * (p_mv_6[:, 0] + p_mv_6[:, 1])).abs()
                    + (p_mv_6[:, 4] - (p_mv_6[:, 0] - 0.5 * p_mv_6[:, 1])).abs()
                    + (p_mv_6[:, 5] - (p_mv_6[:, 1] - 0.5 * p_mv_6[:, 0])).abs()
                ) * 0.25
                einth_mv.append(e_res.mean(dim=-1).cpu().numpy())

                # PPG (ch 12)
                ok_p = m[:, 12].mean(dim=-1) > 0.85
                if ok_p.any():
                    pp, yp = q50[ok_p, 12], y[ok_p, 12]
                    pp = pp - pp.mean(dim=-1, keepdim=True)
                    yp = yp - yp.mean(dim=-1, keepdim=True)
                    ppg_r.append(((pp * yp).sum(dim=-1) / (pp.norm(dim=-1) * yp.norm(dim=-1)).clamp_min(1e-6)).cpu().numpy())

                # Physical ABP (ch 13)
                ok_a = m[:, 13].mean(dim=-1) > 0.85
                if ok_a.any():
                    pa = q50[ok_a, 13] * ch_sd[ok_a, 13:14] + ch_mu[ok_a, 13:14]
                    ya = f_phys[ok_a, 13]
                    abp_mae.append((pa - ya).abs().mean(dim=-1).cpu().numpy())
                    pa0 = pa - pa.mean(dim=-1, keepdim=True)
                    ya0 = ya - ya.mean(dim=-1, keepdim=True)
                    abp_r.append(((pa0 * ya0).sum(dim=-1) / (pa0.norm(dim=-1) * ya0.norm(dim=-1)).clamp_min(1e-6)).cpu().numpy())
                    pa2 = pa[:, :250] - pa[:, :250].mean(dim=-1, keepdim=True)
                    ya2 = ya[:, :250] - ya[:, :250].mean(dim=-1, keepdim=True)
                    abp_r2s.append(((pa2 * ya2).sum(dim=-1) / (pa2.norm(dim=-1) * ya2.norm(dim=-1)).clamp_min(1e-6)).cpu().numpy())

                # 1 Hz coherent vitals
                ym_v = b["y_vit_m"].float()
                yv_v = b["y_vit"].float()
                if ym_v[:, :, 0].sum() > 0:
                    map_mae.append((out["map_q3"][:, :, 1].float()[ym_v[:, :, 0] > 0.5] - yv_v[:, :, 0][ym_v[:, :, 0] > 0.5]).abs().cpu().numpy())
                if ym_v[:, :, 1].sum() > 0:
                    sbp_mae.append((out["sbp_med"].float()[ym_v[:, :, 1] > 0.5] - yv_v[:, :, 1][ym_v[:, :, 1] > 0.5]).abs().cpu().numpy())
                if ym_v[:, :, 2].sum() > 0:
                    dbp_mae.append((out["dbp_med"].float()[ym_v[:, :, 2] > 0.5] - yv_v[:, :, 2][ym_v[:, :, 2] > 0.5]).abs().cpu().numpy())
                if ym_v[:, :, 3].sum() > 0:
                    hr_mae.append((out["hr_q3"][:, :, 1].float()[ym_v[:, :, 3] > 0.5] - yv_v[:, :, 3][ym_v[:, :, 3] > 0.5]).abs().cpu().numpy())

            per_lead_r = [float(np.mean(np.concatenate(b))) if b else float("nan") for b in lead_r]
            per_lead_r2s = [float(np.mean(np.concatenate(b))) if b else float("nan") for b in lead_r2s]
            per_lead_mae = [float(np.mean(np.concatenate(b))) if b else float("nan") for b in lead_mae_mv]
            out_d: dict[str, float] = {
                "n_chunks": int(len(ds)),
                "lead_II_r": round(per_lead_r[1], 4) if np.isfinite(per_lead_r[1]) else float("nan"),
                "lead_II_r2s": round(per_lead_r2s[1], 4) if np.isfinite(per_lead_r2s[1]) else float("nan"),
                "lead_V5_r": round(per_lead_r[10], 4) if np.isfinite(per_lead_r[10]) else float("nan"),
                "mean_12l_r": round(float(np.nanmean(per_lead_r)), 4) if any(np.isfinite(per_lead_r)) else float("nan"),
                "mean_12l_r2s": round(float(np.nanmean(per_lead_r2s)), 4) if any(np.isfinite(per_lead_r2s)) else float("nan"),
                "precordial_v1_v6_r": round(float(np.nanmean(per_lead_r[6:12])), 4) if any(np.isfinite(per_lead_r[6:12])) else float("nan"),
                "mean_12l_mae_mv": round(float(np.nanmean(per_lead_mae)), 4) if any(np.isfinite(per_lead_mae)) else float("nan"),
                "einthoven_err_mv": round(float(np.mean(np.concatenate(einth_mv))), 4) if einth_mv else float("nan"),
                "ecg_cov80": round(float(np.mean(np.concatenate(cov80))), 4) if cov80 else float("nan"),
            }
            if ppg_r:
                out_d["ppg_r"] = round(float(np.mean(np.concatenate(ppg_r))), 4)
            if abp_mae:
                out_d["abp_wav_mae_mmhg"] = round(float(np.mean(np.concatenate(abp_mae))), 3)
                out_d["abp_r"] = round(float(np.mean(np.concatenate(abp_r))), 4)
                out_d["abp_r2s"] = round(float(np.mean(np.concatenate(abp_r2s))), 4)
            if map_mae:
                out_d["map_mae_mmhg"] = round(float(np.mean(np.concatenate(map_mae))), 3)
            if sbp_mae:
                out_d["sbp_mae_mmhg"] = round(float(np.mean(np.concatenate(sbp_mae))), 3)
            if dbp_mae:
                out_d["dbp_mae_mmhg"] = round(float(np.mean(np.concatenate(dbp_mae))), 3)
            if hr_mae:
                out_d["hr_mae_bpm"] = round(float(np.mean(np.concatenate(hr_mae))), 3)
            return out_d

        results[mode] = _run_pass("real")
        if run_blind_controls and mode in ("icu_all", "ecg12_full"):
            key_m = "abp_wav_mae_mmhg" if mode == "icu_all" else "mean_12l_r"
            results[f"signal_blind_controls_{mode}"] = {
                c: _run_pass(c).get(key_m) for c in ("noise", "zero", "mismatch", "shuffled", "prior_only")
            }
    return results


def export_ham_wav_onnx(model: SwinusHAMWav14LModel, out_dir: Path, model_name: str) -> dict[str, Any]:
    """Export `swinus-ham-wav14l` to FP32 + Selective QUInt8 ONNX opset-17 & measure CPU latency."""
    m_cpu = model.cpu().eval()

    class _Wrap(nn.Module):
        def __init__(self, m: SwinusHAMWav14LModel):
            super().__init__()
            self.m = m

        def forward(self, cw: Tensor, co: Tensor, sc: Tensor, so: Tensor, mp: Tensor, av: Tensor):
            return self.m.forward_onnx_tensors(cw, co, sc, so, mp, av)

    wrap = _Wrap(m_cpu).eval()
    dummy = (
        torch.zeros(1, N_WAV_CH, m_cpu.ctx_n),
        torch.ones(1, N_WAV_CH, m_cpu.ctx_n),
        torch.zeros(1, 7, m_cpu.ctx_n // 125),
        torch.ones(1, 7, m_cpu.ctx_n // 125),
        torch.ones(1, N_WAV_CH),
        torch.tensor([[80.0, 120.0, 62.0, 75.0, 1.0]]),
    )
    fp32_p = out_dir / f"{model_name}_fp32.onnx"
    int8_p = out_dir / f"{model_name}_int8.onnx"
    torch.onnx.export(
        wrap, dummy, str(fp32_p),
        input_names=["ctx_wav", "ctx_obs", "slow_cov", "slow_obs", "mod_present", "anc_vec"],
        output_names=["fut_wav_q3", "map_q3", "sbp_med", "dbp_med", "hr_q3"],
        dynamic_axes={k: {0: "B"} for k in ("ctx_wav", "ctx_obs", "slow_cov", "slow_obs", "mod_present", "anc_vec")},
        opset_version=17, dynamo=False,
    )
    info: dict[str, Any] = {"fp32_mb": round(fp32_p.stat().st_size / 1e6, 2)}
    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        om = onnx.load(str(fp32_p))
        excl = [n.name for n in om.graph.node if any(k in n.name.lower() for k in ("wav_patch_head", "vit_head", "ref_in", "ref_d3", "ref_d9", "ref_out"))]
        quantize_dynamic(
            str(fp32_p), str(int8_p), weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=excl, per_channel=True,
        )
        info["int8_mb"] = round(int8_p.stat().st_size / 1e6, 2)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        feeds = dict(zip(["ctx_wav", "ctx_obs", "slow_cov", "slow_obs", "mod_present", "anc_vec"], [d.numpy() for d in dummy]))
        sess = ort.InferenceSession(str(int8_p), sess_options=so, providers=["CPUExecutionProvider"])
        for _ in range(3):
            sess.run(None, feeds)
        t0 = time.perf_counter()
        for _ in range(25):
            o = sess.run(None, feeds)
        info["cpu_ms_per_patient"] = round((time.perf_counter() - t0) * 1000.0 / 25.0, 2)
        with torch.no_grad():
            pt_o = wrap(*dummy)[0].numpy()
        info["int8_max_abs_diff"] = round(float(np.max(np.abs(o[0] - pt_o))), 4)
    except Exception as e:
        info["onnxruntime_note"] = repr(e)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-ham-dir", type=Path, default=None)
    ap.add_argument("--wav-12lead-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="swinus-ham-wav14l-55m")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.08)
    ap.add_argument("--icu-frac", type=float, default=0.55)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="cautious_normuon")
    ap.add_argument("--prior-version", choices=("v2", "v3"), default="v3")
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--kd-weight", type=float, default=0.45)
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate = EvaluationGate(test_locked=True)

    ds_tr = SwinusHAMWav14LDataset(
        wav_ham_dir=args.wav_ham_dir, wav_12lead_dir=args.wav_12lead_dir,
        split="train", eval_mode="random", gate=gate, seed=args.seed,
    )
    w_tr = ds_tr.balanced_weights(alpha=0.5, icu_frac=args.icu_frac)
    sampler = WeightedRandomSampler(torch.from_numpy(w_tr), num_samples=max(len(ds_tr), args.batch_size * 16), replacement=True)
    loader = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=3, pin_memory=True, drop_last=True)

    model = SwinusHAMWav14LModel(
        d_model=args.d_model, depth=args.depth, n_heads=args.n_heads, drop=args.drop,
        prior_version=args.prior_version,
    ).to(device)
    teacher: SwinusHAMWav14LModel | None = None
    if args.teacher_ckpt is not None and args.teacher_ckpt.exists():
        tck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
        tcfg = tck.get("config", {})
        teacher = SwinusHAMWav14LModel(
            d_model=int(tcfg.get("d_model", 512)),
            depth=int(tcfg.get("depth", 10)),
            n_heads=int(tcfg.get("n_heads", 8)),
            drop=0.0,
            prior_version=str(tcfg.get("prior_version", "v2")),
        ).to(device)
        teacher.load_state_dict(tck["state_dict"], strict=True)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[{args.model_name}] {args.prior_version} params={n_p/1e6:.2f}M train_items={len(ds_tr)} opt={args.optimizer} steps={args.steps} teacher={args.teacher_ckpt}", flush=True)

    opt = build_optimizer(
        [{"named_params": list(model.named_parameters()), "lr": args.lr, "group_tag": "all"}],
        optimizer_name=args.optimizer, weight_decay=args.weight_decay, muon_lr_mult=1.8, tag=args.model_name,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    ema_shadow = {n: p.detach().float().clone() for n, p in model.named_parameters()} if args.ema_decay > 0 else None

    @contextmanager
    def _ema_ctx():
        if not ema_shadow:
            yield
            return
        saved = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in ema_shadow:
                    saved[n] = p.data.detach().clone()
                    p.data.copy_(ema_shadow[n].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in saved:
                        p.data.copy_(saved[n])

    best_score = float("inf")
    history: list[dict[str, Any]] = []
    it = iter(loader)
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        warm = min(400, max(50, args.steps // 15))
        sc = float(step) / float(warm) if step <= warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc

        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        model.train()
        opt.zero_grad(set_to_none=True)
        t_out = None
        if teacher is not None:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                t_out = teacher(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(b)
            loss, parts = _ham_wav14_loss(out, b, teacher_out=t_out, kd_weight=(args.kd_weight if teacher is not None else 0.0))

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            print(f"  [{args.model_name}] WARN step={step} non-finite loss skipped", flush=True)
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        if not torch.isfinite(grad_norm):
            opt.zero_grad(set_to_none=True)
            print(f"  [{args.model_name}] WARN step={step} non-finite grad_norm skipped", flush=True)
            continue
        opt.step()
        if ema_shadow is not None:
            dec = min(args.ema_decay, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ema_shadow:
                        ema_shadow[n].mul_(dec).add_(p.detach().float(), alpha=1.0 - dec)

        if step % 250 == 0 or step == 1:
            print(
                f"  [{args.model_name}] step={step}/{args.steps} loss={loss.item():.4f} "
                f"pin={parts['pin']:.3f} corr={parts['corr']:.3f} env={parts['env']:.3f} "
                f"spec={parts['spec']:.3f} einth={parts['einth']:.3f} map={parts['map']:.3f} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            with _ema_ctx():
                val_res = evaluate_ham_wav14(model, args.wav_ham_dir, args.wav_12lead_dir, args.batch_size, device, gate, run_blind_controls=False)
                ma = val_res.get("icu_all", {})
                mc = val_res.get("icu_cuff_no_abp", {})
                m12 = val_res.get("ecg12_full", {})
                m1to12 = val_res.get("ecg12_from_1lead_II", {})
                m2to12 = val_res.get("ecg12_from_2lead_II_V5", {})
                # Joint composite val score across ICU BP waveform + MAP + 12-Lead ECG forecasting!
                abp_term = (
                    0.45 * float(ma.get("abp_wav_mae_mmhg", 12.0))
                    + 0.45 * float(mc.get("abp_wav_mae_mmhg", 12.0))
                    + 0.30 * float(ma.get("map_mae_mmhg", 4.0))
                    + 0.30 * float(mc.get("map_mae_mmhg", 6.0))
                    - 2.5 * float(ma.get("abp_r2s", 0.0))
                    - 1.5 * float(mc.get("abp_r2s", 0.0))
                )
                ecg_term = (
                    -3.5 * float(m12.get("mean_12l_r2s", 0.0))
                    - 2.0 * float(m2to12.get("mean_12l_r2s", 0.0))
                    - 1.5 * float(m1to12.get("mean_12l_r2s", 0.0))
                    - 1.5 * float(ma.get("lead_II_r2s", 0.0))
                )
                score = abp_term + ecg_term
                print(
                    f"  [VAL {args.model_name}@{step}] SCORE={score:.4f} | "
                    f"ICU_ALL(abpMAE={ma.get('abp_wav_mae_mmhg')} abp_r2s={ma.get('abp_r2s')} abp_r={ma.get('abp_r')} II_r2s={ma.get('lead_II_r2s')} MAP={ma.get('map_mae_mmhg')}) | "
                    f"CUFF_NO_ABP(abpMAE={mc.get('abp_wav_mae_mmhg')} abp_r2s={mc.get('abp_r2s')} MAP={mc.get('map_mae_mmhg')}) | "
                    f"12L_FULL(r2s={m12.get('mean_12l_r2s')} r={m12.get('mean_12l_r')} V1-6={m12.get('precordial_v1_v6_r')} einth={m12.get('einthoven_err_mv')}mV) | "
                    f"1L->12L(r2s={m1to12.get('mean_12l_r2s')}) 2L->12L(r2s={m2to12.get('mean_12l_r2s')})",
                    flush=True,
                )
                history.append({"step": step, "score": round(score, 4), "val": val_res})
                if score < best_score:
                    best_score = score
                    torch.save(
                        {
                            "model_name": args.model_name,
                            "arch": "swinus_ham_wav14l",
                            "step": step,
                            "best_score": best_score,
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        },
                        args.out_dir / f"{args.model_name}_best.pt",
                    )

    best_val_full = None
    onnx_info = None
    best_p = args.out_dir / f"{args.model_name}_best.pt"
    if best_p.exists():
        ck = torch.load(best_p, map_location="cpu", weights_only=False)
        model.to(device).load_state_dict(ck["state_dict"], strict=True)
        best_val_full = evaluate_ham_wav14(model, args.wav_ham_dir, args.wav_12lead_dir, args.batch_size, device, gate, run_blind_controls=True)
        print(f"[{args.model_name}] BEST VAL + 5 BLIND CONTROLS: {json.dumps(best_val_full)}", flush=True)
        if args.export_onnx:
            onnx_info = export_ham_wav_onnx(model, args.out_dir, args.model_name)
            print(f"[{args.model_name}] ONNX EXPORT: {json.dumps(onnx_info)}", flush=True)

    rep = {
        "model_name": args.model_name,
        "arch": "swinus_ham_wav14l",
        "params": n_p,
        "best_val_score": round(best_score, 4),
        "best_val": best_val_full,
        "onnx": onnx_info,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / f"metrics_{args.model_name}_val.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[{args.model_name}] DONE best_val_score={best_score:.4f} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
