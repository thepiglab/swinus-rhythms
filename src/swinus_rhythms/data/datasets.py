"""High-throughput mmap PyTorch datasets for `swinus-*` forecasting and 125 Hz waveform modeling.

Enforces:
- Strict `EvaluationGate` (`test_locked=True` by default — cannot read `test` or `ext_*` accidentally!).
- Deterministic fixed validation origins for apples-to-apples comparison across all `swinus-*` waves.
- Native multi-mode clinical support in ONE single dataset:
    * `mode="invasive"`      : continuous arterial line MAP/SBP/DBP + all covariates
    * `mode="cuff_anchored"` : continuous arterial MAP/SBP/DBP/dPdt/PPV MASKED between sparse
                               intermittent cuff ticks (`q5m..q30m`), while ECG/HR/SpO2/PR/RESP/PPG_amp
                               remain continuous + explicit `[last_cuff_MAP, last_cuff_SBP, last_cuff_DBP, log(1+dt)]`!
    * `mode="mixed"`         : trains a single `swinus` model across BOTH invasive & cuff-anchored modes!
- Delay-aware ±400 ms per-channel shift augmentation + AIM modality dropout for 125 Hz ECG+PPG+ABP.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from swinus_rhythms.schema import (
    ABP_INT16_SCALE_MMHG,
    ECG_INT16_SCALE_MV,
    INT16_MISSING,
    PPG_INT16_SCALE_UNIT,
)
from swinus_rhythms.splits import EvaluationGate


def _last_finite(x: np.ndarray) -> float:
    idx = np.flatnonzero(np.isfinite(x))
    return float(x[idx[-1]]) if len(idx) > 0 else float("nan")


def build_eval_origins(
    series: np.ndarray,
    offsets: np.ndarray,
    ctx_len: int,
    hor_len: int,
    stride: int,
    max_origins_per_rec: int = 12,
    min_ctx_valid_frac: float = 0.50,
    min_fut_valid_frac: float = 0.50,
) -> np.ndarray:
    """Build deterministic `[N, 2]` array of `(rec_idx, origin_rel_t)` with valid MAP context & future."""
    origins: list[tuple[int, int]] = []
    n_recs = len(offsets) - 1
    for r in range(n_recs):
        a, b = int(offsets[r]), int(offsets[r + 1])
        L = b - a
        if L < ctx_len + hor_len:
            continue
        map_col = series[a:b, 0]
        ok = np.isfinite(map_col)
        if int(ok.sum()) < int(0.4 * (ctx_len + hor_len)):
            continue
        cs = np.concatenate([[0], np.cumsum(ok.astype(np.int32))])
        cands = list(range(ctx_len, L - hor_len + 1, stride))
        valid_cands = []
        min_c = int(min_ctx_valid_frac * ctx_len)
        min_f = int(min_fut_valid_frac * hor_len)
        for t in cands:
            if not ok[t - 1]:
                # Require valid anchor within last 3 steps of origin
                if not np.any(ok[max(0, t - 3) : t]):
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


class SwinusForecastDataset(Dataset):
    """Multi-cadence (`1hz`, `10s`, `1m`) hemodynamic forecasting dataset supporting Mode 1 & Mode 2."""

    # Base 16 packed channels:
    # 0:MAP, 1:SBP, 2:DBP, 3:HR, 4:SpO2, 5:PR, 6:RESP, 7:EtCO2, 8:Temp, 9:CVP,
    # 10:NIBP_MAP, 11:NIBP_SBP, 12:NIBP_DBP, 13:ABP_dpdt_max, 14:ABP_ppv, 15:PPG_amp
    INVASIVE_ONLY_COLS = (0, 1, 2, 13, 14)  # Masked between cuff ticks in Mode 2!
    NONINVASIVE_COV_COLS = (3, 4, 5, 6, 7, 8, 9, 15)  # Always allowed in Mode 2

    def __init__(
        self,
        store_dir: Path,
        split: str,
        ctx_len: int,
        hor_len: int,
        stride: int = 30,
        max_origins_per_rec: int = 24,
        mode: str = "invasive",  # "invasive" | "cuff_anchored" | "mixed"
        cuff_interval_steps: int = 90,  # e.g. 90 steps @ 10s = 15 min cuff cycle; 15 @ 1m = 15 min
        cuff_prob_in_mixed: float = 0.40,
        origin_ctx_len: int | None = None,
        gate: EvaluationGate | None = None,
        seed: int = 2026,
    ):
        super().__init__()
        if gate is None:
            gate = EvaluationGate(test_locked=True)
        gate.check_allowed(split)

        self.store_dir = Path(store_dir)
        self.split = split
        self.ctx_len = int(ctx_len)
        self.origin_ctx_len = int(origin_ctx_len) if (origin_ctx_len and origin_ctx_len > 0) else self.ctx_len
        self.hor_len = int(hor_len)
        self.mode = mode
        self.cuff_interval_steps = int(cuff_interval_steps)
        self.cuff_prob_in_mixed = float(cuff_prob_in_mixed)
        self.is_train = (split == "train")
        self.seed = int(seed)

        self.series = np.load(self.store_dir / f"series_{split}.npy", mmap_mode="r")
        self.offsets = np.load(self.store_dir / f"offsets_{split}.npy")
        self.records: list[dict[str, Any]] = json.loads((self.store_dir / f"records_{split}.json").read_text())

        # Map subject_id -> integer pid for patient-clustered bootstrap & balanced sampling
        subj_list = sorted({r["subject_id"] for r in self.records})
        self.subj_to_pid = {s: i for i, s in enumerate(subj_list)}
        self.rec_pids = np.asarray([self.subj_to_pid[r["subject_id"]] for r in self.records], dtype=np.int64)
        self.rec_datasets = [r["dataset"] for r in self.records]

        cache_name = f"origins_{split}_L{self.origin_ctx_len}_H{hor_len}_S{stride}_M{max_origins_per_rec}.npy"
        cache_p = self.store_dir / cache_name
        if cache_p.exists():
            self.origins = np.load(cache_p)
        else:
            self.origins = build_eval_origins(
                self.series, self.offsets, self.origin_ctx_len, hor_len, stride, max_origins_per_rec=max_origins_per_rec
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
    ) -> np.ndarray:
        """Strictly TRAIN-ONLY patient-balanced + hypotension-onset + volatility sampling weights."""
        N = len(self.origins)
        if N == 0:
            return np.zeros(0, dtype=np.float64)
        pids = self.rec_pids[self.origins[:, 0]]
        uniq, inv, cnts = np.unique(pids, return_inverse=True, return_counts=True)
        w = (1.0 / np.maximum(cnts[inv], 1.0)) ** float(patient_alpha)

        if vol_boost > 0.0 or hypo_onset_boost > 0.0:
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
                is_onset65 = (last_m >= 68.0) & (y_min < 65.0)
                is_onset60 = (last_m >= 65.0) & (y_min < 60.0)
                mult += float(hypo_onset_boost) * is_onset65.astype(np.float64) + float(hypo_onset_boost) * is_onset60.astype(np.float64)
            w = w * mult
        return w / max(w.sum(), 1e-12)

    def _apply_cuff_mode(self, ctx: np.ndarray, idx: int) -> tuple[np.ndarray, float, float]:
        """Simulate realistic Mode 2 (intermittent NIBP cuff + continuous non-invasive vitals).

        Returns `(modified_ctx [L, 16], anchor_map_used, dt_since_cuff_steps)`.
        """
        L = ctx.shape[0]
        out = ctx.copy()
        if self.is_train:
            rng = np.random.default_rng()
            # Cadence-aware realistic cuff intervals (0.33x..2.0x base -> 5m..30m on BOTH 10s AND 1m!)
            base = max(3, self.cuff_interval_steps)
            cands = sorted({max(2, int(round(base * m))) for m in (0.33, 0.67, 1.0, 1.33, 2.0)})
            interval = int(rng.choice(cands))
            phase = int(rng.integers(0, max(1, interval)))
        else:
            rng = np.random.default_rng(self.seed + idx)
            interval = max(1, self.cuff_interval_steps)
            phase = int(rng.integers(0, interval))

        # Sparse cuff tick mask in history
        cuff_pos = np.arange(phase, L, interval, dtype=np.int64)
        # Ensure at least one cuff reading exists in the past (fallback to last finite MAP)
        map_fin = np.flatnonzero(np.isfinite(ctx[:, 0]))
        valid_ticks = [p for p in cuff_pos if np.isfinite(ctx[p, 0])]
        if not valid_ticks and len(map_fin) > 0:
            # Pick a valid tick at most `interval` steps before end if possible
            target_p = max(0, L - 1 - phase)
            nearest = int(map_fin[np.argmin(np.abs(map_fin - target_p))])
            valid_ticks = [nearest]

        # Mask ALL invasive continuous BP & ABP morphology between cuff ticks!
        out[:, list(self.INVASIVE_ONLY_COLS)] = np.nan
        # Write sparse cuff readings into NIBP_MAP/SBP/DBP AND sparse MAP/SBP/DBP ticks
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

        # Forward-fill ONLY the NIBP_MAP/SBP/DBP (channels 10..12) as causal last-known-cuff hold!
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

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec_i, rel_t = int(self.origins[idx, 0]), int(self.origins[idx, 1])
        a = int(self.offsets[rec_i])
        start_rel = max(0, rel_t - self.ctx_len)
        seg = np.array(self.series[a + start_rel : a + rel_t], dtype=np.float32)
        if seg.shape[0] < self.ctx_len:
            ctx_raw = np.full((self.ctx_len, seg.shape[1]), np.nan, dtype=np.float32)
            ctx_raw[self.ctx_len - seg.shape[0] :] = seg
        else:
            ctx_raw = seg  # [L, 16]
        fut_raw = np.array(self.series[a + rel_t : a + rel_t + self.hor_len], dtype=np.float32)  # [H, 16]

        use_cuff = (
            self.mode == "cuff_anchored"
            or (self.mode == "mixed" and self.is_train and float(np.random.rand()) < self.cuff_prob_in_mixed)
        )
        if use_cuff:
            ctx_use, anchor_map, dt_cuff = self._apply_cuff_mode(ctx_raw, idx)
            mode_flag = 1.0
        else:
            ctx_use = ctx_raw
            anchor_map = _last_finite(ctx_raw[:, 0])
            dt_cuff = 0.0
            mode_flag = 0.0

        if not np.isfinite(anchor_map):
            anchor_map = _last_finite(ctx_raw[:, 0])
        if not np.isfinite(anchor_map):
            anchor_map = 80.0

        # Targets: [H, 4] = MAP, SBP, DBP, HR + masks
        y_4 = fut_raw[:, :4].copy()
        y_mask_4 = np.isfinite(y_4).astype(np.float32)
        y_4_clean = np.where(np.isfinite(y_4), y_4, 0.0).astype(np.float32)

        # Forward hypotension labels across horizon (MAP < 65 & MAP < 60, sustained >= 3 steps or min)
        y_map = fut_raw[:, 0]
        ok_m = np.isfinite(y_map)
        h_s = min(30, self.hor_len)   # 5m @ 10s or 30m @ 1m
        h_m = min(90, self.hor_len)   # 15m @ 10s
        hypo_labels = np.zeros(6, dtype=np.float32)
        hypo_mask = np.zeros(6, dtype=np.float32)
        for ti, thr in enumerate((65.0, 60.0)):
            for hi, h_end in enumerate((h_s, h_m, self.hor_len)):
                seg = y_map[:h_end]
                seg_ok = ok_m[:h_end]
                if int(seg_ok.sum()) >= max(3, h_end // 4):
                    hypo_mask[ti * 3 + hi] = 1.0
                    # Sustained drop: at least 2 readings below threshold (avoids single-sample blip)
                    hypo_labels[ti * 3 + hi] = 1.0 if int(np.sum(seg[seg_ok] < thr)) >= 2 else 0.0

        # Separate MAP target history [L] and 15 covariates [15, L] + explicit time-since-cuff channel
        map_ctx = ctx_use[:, 0].copy()  # [L]
        cov_15 = ctx_use[:, 1:].T.copy()  # [15, L]

        return {
            "map_ctx": torch.from_numpy(map_ctx),                # [L] (with NaNs for missing/masked)
            "cov_ctx": torch.from_numpy(cov_15),                 # [15, L]
            "last_map": torch.tensor(anchor_map, dtype=torch.float32),
            "last_sbp": torch.tensor(_last_finite(ctx_use[:, 1]), dtype=torch.float32),
            "last_dbp": torch.tensor(_last_finite(ctx_use[:, 2]), dtype=torch.float32),
            "last_hr": torch.tensor(_last_finite(ctx_use[:, 3]), dtype=torch.float32),
            "mode_cuff": torch.tensor(mode_flag, dtype=torch.float32),
            "dt_cuff": torch.tensor(dt_cuff, dtype=torch.float32),
            "y": torch.from_numpy(y_4_clean[:, 0]),              # [H] primary MAP target
            "y_mask": torch.from_numpy(y_mask_4[:, 0]),          # [H]
            "y_all": torch.from_numpy(y_4_clean),                # [H, 4] MAP, SBP, DBP, HR
            "y_all_mask": torch.from_numpy(y_mask_4),            # [H, 4]
            "hypo_y": torch.from_numpy(hypo_labels),             # [6]
            "hypo_mask": torch.from_numpy(hypo_mask),            # [6]
            "pid": torch.tensor(int(self.rec_pids[rec_i]), dtype=torch.long),
            "rec_idx": torch.tensor(rec_i, dtype=torch.long),
        }


class SwinusWaveformDataset(Dataset):
    """Mmap-backed 125 Hz synchronized `[ECG_II, ECG_V5, PPG, ABP]` dataset for `swinus-jepa`.

    Supports:
    - Delay-aware ±400 ms per-channel shift augmentation (cures VitalDB/MIMIC hardware skew!).
    - AIM inherited-missingness modality dropout (trains ONE encoder for ECG+PPG, ECG-only, PPG-only).
    - Paired historical cuff anchor (`wav_anchor`, `bp_anchor`, `dt_anchor_s`) from 1-60 min earlier
      in the SAME patient for Mode 2 Cuff-Anchored ECG+PPG -> Continuous BP!
    """

    def __init__(
        self,
        wav_dir: Path,
        split: str,
        max_lag_samples: int = 50,  # 50 @ 125 Hz = ±400 ms!
        aim_drop_p: float = 0.25,
        cuff_anchor_drop_p: float = 0.30,
        require_anchor: bool = False,
        gate: EvaluationGate | None = None,
    ):
        super().__init__()
        if gate is None:
            gate = EvaluationGate(test_locked=True)
        gate.check_allowed(split)

        self.wav_dir = Path(wav_dir)
        self.split = split
        self.is_train = (split == "train")
        self.max_lag_samples = int(max_lag_samples)
        self.aim_drop_p = float(aim_drop_p)
        self.cuff_anchor_drop_p = float(cuff_anchor_drop_p)

        self.wav = np.load(self.wav_dir / f"wav_{split}.npy", mmap_mode="r")      # [N, 4, 3750] int16
        self.y1hz = np.load(self.wav_dir / f"y1hz_{split}.npy", mmap_mode="r")    # [N, 30, 4] float32
        idx_z = np.load(self.wav_dir / f"index_{split}.npz")
        self.t_start_s = idx_z["t_start_s"]
        self.mod_mask = idx_z["mod_mask"]
        self.case_idx = idx_z["case_idx"]
        self.prev_anchor_idx = idx_z["prev_anchor_idx"]
        self.prev_anchor_dt = idx_z["prev_anchor_dt"]
        self.cases: list[dict[str, Any]] = json.loads((self.wav_dir / f"cases_{split}.json").read_text())

        subj_list = sorted({c["subject_id"] for c in self.cases})
        s2p = {s: i for i, s in enumerate(subj_list)}
        self.case_pids = np.asarray([s2p[c["subject_id"]] for c in self.cases], dtype=np.int64)
        self.case_starts = np.asarray([int(c["start_chunk"]) for c in self.cases], dtype=np.int64)
        self.case_counts = np.asarray([int(c["n_chunks"]) for c in self.cases], dtype=np.int64)

        if require_anchor:
            self.valid_indices = np.flatnonzero(self.prev_anchor_idx >= 0)
        else:
            self.valid_indices = np.arange(len(self.t_start_s), dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.valid_indices))

    def patient_sample_weights(self, alpha: float = 0.5) -> np.ndarray:
        pids = self.case_pids[self.case_idx[self.valid_indices]]
        _, inv, cnts = np.unique(pids, return_inverse=True, return_counts=True)
        w = (1.0 / np.maximum(cnts[inv], 1.0)) ** float(alpha)
        return w / max(w.sum(), 1e-12)

    @staticmethod
    def _decode_noninvasive_3ch(q4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Dequantize ONLY `[ECG_II, ECG_V5, PPG]` (ABP channel 3 is NEVER fed as deployment input!)."""
        scales = np.asarray([ECG_INT16_SCALE_MV, ECG_INT16_SCALE_MV, PPG_INT16_SCALE_UNIT], dtype=np.float32)
        q3 = np.asarray(q4[:3], dtype=np.int16)
        mask = (q3 != INT16_MISSING).astype(np.float32)
        x = np.where(q3 != INT16_MISSING, q3.astype(np.float32) * scales[:, None], 0.0).astype(np.float32)
        return x, mask

    @staticmethod
    def _summarize_bp4(y_30x4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute robust window median `[MAP, SBP, DBP, HR]` and finite mask."""
        vals = np.zeros(4, dtype=np.float32)
        mask = np.zeros(4, dtype=np.float32)
        for c in range(4):
            v = y_30x4[:, c]
            fin = v[np.isfinite(v)]
            if len(fin) >= 5:
                vals[c] = float(np.median(fin))
                mask[c] = 1.0
        # Enforce physiological ordering on ground truth summary if SBP/DBP present
        if mask[0] > 0.5:
            if mask[1] > 0.5 and vals[1] <= vals[0] + 2.0:
                mask[1] = 0.0
                vals[1] = 0.0
            if mask[2] > 0.5 and vals[2] >= vals[0] - 2.0:
                mask[2] = 0.0
                vals[2] = 0.0
        return vals, mask

    def _apply_lag_and_aim(self, x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_train:
            return x, mask
        # 1. Delay-aware ±400 ms per-channel shift between ECG and PPG!
        if self.max_lag_samples > 0:
            lag_ppg = int(np.random.randint(-self.max_lag_samples, self.max_lag_samples + 1))
            if lag_ppg != 0:
                x[2] = np.roll(x[2], lag_ppg)
                mask[2] = np.roll(mask[2], lag_ppg)
                if lag_ppg > 0:
                    x[2, :lag_ppg] = 0.0
                    mask[2, :lag_ppg] = 0.0
                else:
                    x[2, lag_ppg:] = 0.0
                    mask[2, lag_ppg:] = 0.0
        # 2. AIM modality dropout: keep at least ONE valid modality among {ECG_II, PPG}!
        has_ecg = bool(mask[0].mean() > 0.5)
        has_ppg = bool(mask[2].mean() > 0.5)
        if has_ecg and has_ppg and float(np.random.rand()) < self.aim_drop_p:
            drop_ch = 2 if float(np.random.rand()) < 0.5 else 0
            x[drop_ch] = 0.0
            mask[drop_ch] = 0.0
            if drop_ch == 0:
                x[1] = 0.0
                mask[1] = 0.0
        elif bool(mask[1].mean() > 0.5) and float(np.random.rand()) < 0.35:
            # Drop secondary ECG lead V5 often so single-lead ECG_II works standalone!
            x[1] = 0.0
            mask[1] = 0.0
        return x, mask

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        idx = int(self.valid_indices[i])
        x_curr, m_curr = self._decode_noninvasive_3ch(self.wav[idx])
        x_curr, m_curr = self._apply_lag_and_aim(x_curr, m_curr)
        y_curr, ym_curr = self._summarize_bp4(np.asarray(self.y1hz[idx], dtype=np.float32))

        anc_idx = int(self.prev_anchor_idx[idx])
        dt_s_raw = int(self.prev_anchor_dt[idx])
        # Multi-anchor strictly-causal training augmentation: pair chunk `idx` with ANY earlier
        # chunk in the SAME patient stay within [60s .. 3600s] (~8x more diverse BP-swing pairs!)
        if self.is_train and anc_idx >= 0:
            ci_cur = int(self.case_idx[idx])
            c_start = int(self.case_starts[ci_cur])
            if idx > c_start:
                t_now = int(self.t_start_s[idx])
                prev_ts = self.t_start_s[c_start:idx]
                dts = t_now - prev_ts
                ok_prev = np.flatnonzero((dts >= 60) & (dts <= 3600))
                if len(ok_prev) > 0:
                    pick = int(ok_prev[np.random.randint(0, len(ok_prev))])
                    anc_idx = c_start + pick
                    dt_s_raw = int(dts[pick])

        has_anc = anc_idx >= 0
        if has_anc and self.is_train and float(np.random.rand()) < self.cuff_anchor_drop_p:
            has_anc = False  # Mode 3 calibration-free training step!

        if has_anc:
            x_anc, m_anc = self._decode_noninvasive_3ch(self.wav[anc_idx])
            x_anc, m_anc = self._apply_lag_and_aim(x_anc, m_anc)
            y_anc, ym_anc = self._summarize_bp4(np.asarray(self.y1hz[anc_idx], dtype=np.float32))
            dt_s = float(max(0, dt_s_raw))
            anc_flag = 1.0 if ym_anc[0] > 0.5 else 0.0
        else:
            x_anc = np.zeros_like(x_curr)
            m_anc = np.zeros_like(m_curr)
            y_anc = np.zeros(4, dtype=np.float32)
            ym_anc = np.zeros(4, dtype=np.float32)
            dt_s = 0.0
            anc_flag = 0.0

        ci = int(self.case_idx[idx])
        return {
            "x_curr": torch.from_numpy(x_curr),            # [3, 3750] (ECG_II, ECG_V5, PPG)
            "m_curr": torch.from_numpy(m_curr),            # [3, 3750]
            "y_curr": torch.from_numpy(y_curr),            # [4] (MAP, SBP, DBP, HR)
            "ym_curr": torch.from_numpy(ym_curr),          # [4]
            "x_anc": torch.from_numpy(x_anc),              # [3, 3750]
            "m_anc": torch.from_numpy(m_anc),              # [3, 3750]
            "y_anc": torch.from_numpy(y_anc),              # [4]
            "ym_anc": torch.from_numpy(ym_anc),            # [4]
            "has_anc": torch.tensor(anc_flag, dtype=torch.float32),
            "dt_s": torch.tensor(dt_s, dtype=torch.float32),
            "pid": torch.tensor(int(self.case_pids[ci]), dtype=torch.long),
            "case_idx": torch.tensor(ci, dtype=torch.long),
        }
