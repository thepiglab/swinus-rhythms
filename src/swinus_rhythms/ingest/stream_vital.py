"""Burst-CPU `$SLURM_TMPDIR` streaming extractor for VitalDB (6,388 OR cases) and
Hospital Clinic de Barcelona SICU (4,349 EU SICU cases) from `physionet-open` S3.

Zero raw `.vital` bloat on Lustre:
1. Downloads each `.vital` file from anonymous `https://physionet-open.s3.amazonaws.com/`
   directly into node-local `$SLURM_TMPDIR` (deleted immediately after extraction).
2. Extracts TWO synchronized, lossless-quality artifacts per case:
   - `num_1hz/<case_id>.npz`: 1 Hz canonical `BASE_NUMERIC_CHANNELS` (13 ch),
     strictly causal waveform morphology features (7 ch), AND surgical drug infusion
     rates (VitalDB, 9 ch) — preserving sparse NIBP update indices!
   - `wav_125hz/<case_id>.npz` (when invasive ABP or ECG+PPG waveforms exist):
     compact 125 Hz `int16` `[ECG_II, ECG_V5/ECG2, PPG, ABP]` where:
       * ECG uses strictly causal 0.05 Hz Butterworth HPF (subtracting initial 2s median
         first to eliminate startup step) at 0.002 mV/unit.
       * ABP has ZERO high-pass filtering (DC level IS MAP!) at exact 0.01 mmHg/unit.
       * PPG is causally robust-scaled at 1e-4/unit.
       * Missing samples are encoded as INT16_MISSING = -32768.
3. Records `subjectid` (VitalDB clinical_data.csv), `dtstart`, `CASE_EPOCH` offset,
   exact track mapping, and channel completeness in `meta/<case_id>.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.parse
import urllib.request

import numpy as np
from scipy import signal

from swinus_rhythms.ingest.s3_fetch import S3_BASE, list_s3_objects
from swinus_rhythms.schema import (
    ABP_INT16_SCALE_MMHG,
    BASE_NUMERIC_CHANNELS,
    ECG_INT16_SCALE_MV,
    INT16_MISSING,
    PHYS_BOUNDS,
    PPG_INT16_SCALE_UNIT,
)

# VitalDB arrhythmia epoch bug threshold constant
VITALDB_CASE_EPOCH = 4102444800.0

# Track suffix matching tables (case-insensitive, ordered by clinical preference)
NUMERIC_TRACK_CANDIDATES: dict[str, tuple[str, ...]] = {
    "MAP": ("art_mbp", "abp_mean", "abpmean", "art_mean", "bp_mean", "fem_mbp", "ibp1_mbp", "p1_mean", "abp_m"),
    "SBP": ("art_sbp", "abp_sys", "abpsys", "art_sys", "bp_sys", "sbp", "fem_sbp", "ibp1_sbp", "p1_sys", "abp_s"),
    "DBP": ("art_dbp", "abp_dias", "abpdias", "abp_dia", "art_dias", "art_dia", "bp_dia", "dbp", "fem_dbp", "ibp1_dbp", "p1_dias", "abp_d"),
    "HR": ("hr", "ecg_hr", "heart_rate"),
    "SpO2": ("pleth_spo2", "pleth_sat_o2", "spo2", "sat"),
    "PR": ("pleth_hr", "pulse", "pr", "spo2_pr"),
    "RESP": ("rr", "rr_co2", "vent_rr", "resp", "awrr", "resp_rate"),
    "EtCO2": ("etco2", "away_co2_et", "etco2_mmhg"),
    "Temp": ("bt", "temp", "t1", "temp1"),
    "CVP": ("cvp", "cvp_mean"),
    "NIBP_MAP": ("nibp_mbp", "nbp_mean", "nbpmean", "nibp_mean"),
    "NIBP_SBP": ("nibp_sbp", "nbp_sys", "nbpsys", "nibp_sys"),
    "NIBP_DBP": ("nibp_dbp", "nbp_dias", "nbpdias", "nibp_dias"),
}

# Channels that MUST use exact track-suffix matching only so invasive ABP ("bp_mean")
# can NEVER substring-collide with non-invasive cuff ("nbp_mean" / "nibp_mean")!
EXACT_ONLY_NUMERIC_CHANNELS: frozenset[str] = frozenset({
    "MAP", "SBP", "DBP", "NIBP_MAP", "NIBP_SBP", "NIBP_DBP", "EtCO2",
})

WAVEFORM_TRACK_CANDIDATES: dict[str, tuple[str, ...]] = {
    "ECG_II": ("snuadc/ecg_ii", "ecg_ii", "ii", "ecg2", "ecg_wav", "ecg"),
    "ECG_V5": ("snuadc/ecg_v5", "ecg_v5", "v5", "ecg_v", "v", "ecg_i", "i", "ecg_iii", "iii"),
    "PPG": ("snuadc/pleth", "pleth", "ppg", "pleth_wav", "spo2_wav"),
    "ABP": ("snuadc/art", "art", "abp", "abp_wav", "bp_wav", "art_wav", "ibp1", "fem"),
}

DRUG_CHANNELS: tuple[str, ...] = (
    "PPF20_RATE",   # Propofol infusion rate
    "RFTN20_RATE",  # Remifentanil infusion rate
    "NEPI_RATE",    # Norepinephrine rate
    "PHEN_RATE",    # Phenylephrine rate
    "EPH_RATE",     # Ephedrine rate
    "EXP_SEVO",     # Expired Sevoflurane %
    "EXP_DES",      # Expired Desflurane %
    "EXP_ISO",      # Expired Isoflurane %
    "MAC",          # Minimum Alveolar Concentration
)

DRUG_TRACK_CANDIDATES: dict[str, tuple[str, ...]] = {
    "PPF20_RATE": ("ppf20_rate", "ppf_rate", "propofol_rate"),
    "RFTN20_RATE": ("rftn20_rate", "rftn50_rate", "remi_rate"),
    "NEPI_RATE": ("nepi_rate", "norepi_rate", "norad_rate"),
    "PHEN_RATE": ("phen_rate", "phenylephrine_rate", "pe_rate"),
    "EPH_RATE": ("eph_rate", "ephedrine_rate"),
    "EXP_SEVO": ("exp_sevo", "etsevo"),
    "EXP_DES": ("exp_des", "etdes"),
    "EXP_ISO": ("exp_iso", "etiso"),
    "MAC": ("mac",),
}


def find_track(
    tracks: list[str],
    candidates: tuple[str, ...],
    exclude: set[str] | None = None,
    allow_substring: bool = True,
) -> str | None:
    exclude = exclude or set()
    lower_map = [(t, t.lower(), t.split("/")[-1].strip().lower()) for t in tracks if t not in exclude]
    # 1. Exact full-name or exact suffix match
    for cand in candidates:
        c = cand.lower()
        for orig, full, suf in lower_map:
            if full == c or suf == c:
                return orig
    if not allow_substring:
        return None
    # 2. Substring fallback on suffix only for unambiguous multi-char tokens
    for cand in candidates:
        c = cand.lower()
        if len(c) < 4:
            continue
        for orig, _, suf in lower_map:
            if c in suf:
                return orig
    return None


def causal_ecg_hpf(x: np.ndarray, fs: float = 125.0, cutoff_hz: float = 0.05) -> np.ndarray:
    """Strictly causal 2nd-order Butterworth HPF removing baseline wander."""
    arr = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(arr)
    if not np.any(fin):
        return np.full_like(arr, np.nan)
    # Fill short internal NaNs causally (ffill) before filtering, then re-mask NaNs after
    filled = arr.copy()
    first_valid = int(np.flatnonzero(fin)[0])
    # Subtract median of initial 2s valid window to eliminate startup step transient
    init_end = min(len(arr), first_valid + int(2 * fs))
    init_seg = arr[first_valid:init_end]
    init_med = float(np.nanmedian(init_seg)) if np.any(np.isfinite(init_seg)) else 0.0
    filled[:first_valid] = init_med
    for i in range(first_valid + 1, len(filled)):
        if not np.isfinite(filled[i]):
            filled[i] = filled[i - 1]
    filled -= init_med
    sos = signal.butter(2, cutoff_hz / (0.5 * fs), btype="highpass", output="sos")
    y = signal.sosfilt(sos, filled)
    y[~fin] = np.nan
    return y


def quantize_int16(x: np.ndarray, scale: float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(arr)
    q = np.full(arr.shape, INT16_MISSING, dtype=np.int16)
    if np.any(fin):
        scaled = np.rint(arr[fin] / scale)
        clipped = np.clip(scaled, -32767, 32767).astype(np.int16)
        q[fin] = clipped
    return q


def extract_abp_1hz_morphology(abp_125: np.ndarray, n_sec: int, fs: int = 125) -> dict[str, np.ndarray]:
    """Compute strictly causal 1 Hz ABP beat-summary & SQI features from 125 Hz ABP waveform.

    Each 1-second bin `[s*fs : (s+1)*fs]` uses ONLY samples inside that second (zero lookahead).
    """
    n_tot = n_sec * fs
    x = np.full(n_tot, np.nan, dtype=np.float64)
    k = min(len(abp_125), n_tot)
    x[:k] = abp_125[:k]
    # Hard physiological waveform bounds before binning (drops flushes >300 & zeroing <10)
    bad = np.isfinite(x) & ((x < 10.0) | (x > 300.0))
    x[bad] = np.nan
    mat = x.reshape(n_sec, fs)
    fin_frac = np.mean(np.isfinite(mat), axis=1)

    abp_mean = np.full(n_sec, np.nan, dtype=np.float32)
    abp_sys = np.full(n_sec, np.nan, dtype=np.float32)
    abp_dias = np.full(n_sec, np.nan, dtype=np.float32)
    dpdt_max = np.full(n_sec, np.nan, dtype=np.float32)
    sqi = np.zeros(n_sec, dtype=np.float32)

    ok_rows = fin_frac >= 0.7
    if np.any(ok_rows):
        sub = mat[ok_rows]
        m = np.nanmean(sub, axis=1)
        s = np.nanpercentile(sub, 97, axis=1)
        d = np.nanpercentile(sub, 3, axis=1)
        pp = s - d
        diff = np.diff(sub, axis=1) * fs  # mmHg/s
        dp = np.nanpercentile(diff, 99, axis=1)
        # Valid arterial beat morphology check (Gardner 1981 / Sun 2006)
        good_beat = (
            (m >= 20.0) & (m <= 250.0) & (s <= 300.0) & (d >= 10.0)
            & (pp >= 8.0) & (pp <= 180.0) & (dp >= 50.0) & (dp <= 3000.0)
        )
        abp_mean[ok_rows] = np.where(good_beat, m, np.nan).astype(np.float32)
        abp_sys[ok_rows] = np.where(good_beat, s, np.nan).astype(np.float32)
        abp_dias[ok_rows] = np.where(good_beat, d, np.nan).astype(np.float32)
        dpdt_max[ok_rows] = np.where(good_beat, dp, np.nan).astype(np.float32)
        sqi[ok_rows] = np.where(good_beat, fin_frac[ok_rows], 0.0).astype(np.float32)

    # Strictly causal 10-second respiratory Pulse Pressure Variation (PPV %)
    pp_1hz = abp_sys - abp_dias
    ppv = np.full(n_sec, np.nan, dtype=np.float32)
    for i in range(9, n_sec):
        seg = pp_1hz[i - 9 : i + 1]
        fv = seg[np.isfinite(seg)]
        if len(fv) >= 6:
            pmax, pmin = float(np.max(fv)), float(np.min(fv))
            denom = 0.5 * (pmax + pmin)
            if denom > 5.0:
                ppv[i] = float(np.clip(100.0 * (pmax - pmin) / denom, 0.0, 100.0))

    return {
        "ABP_mean_wav": abp_mean,
        "ABP_sys_wav": abp_sys,
        "ABP_dias_wav": abp_dias,
        "ABP_dpdt_max": dpdt_max,
        "ABP_ppv": ppv,
        "ABP_sqi": sqi,
    }


def extract_simple_wav_sqi(wav_125: np.ndarray, n_sec: int, fs: int = 125) -> tuple[np.ndarray, np.ndarray]:
    """Return `(amp_1hz, sqi_1hz)` for PPG or ECG using strictly per-second bins."""
    n_tot = n_sec * fs
    x = np.full(n_tot, np.nan, dtype=np.float64)
    k = min(len(wav_125), n_tot)
    x[:k] = wav_125[:k]
    mat = x.reshape(n_sec, fs)
    fin_frac = np.mean(np.isfinite(mat), axis=1)
    amp = np.full(n_sec, np.nan, dtype=np.float32)
    sqi = np.zeros(n_sec, dtype=np.float32)
    ok = fin_frac >= 0.7
    if np.any(ok):
        sub = mat[ok]
        p95 = np.nanpercentile(sub, 95, axis=1)
        p05 = np.nanpercentile(sub, 5, axis=1)
        sp = p95 - p05
        nonflat = sp > 1e-4
        amp[ok] = np.where(nonflat, sp, np.nan).astype(np.float32)
        sqi[ok] = np.where(nonflat, fin_frac[ok], 0.0).astype(np.float32)
    return amp, sqi


def _download_s3_to(key: str, dst: Path, max_attempts: int = 4) -> bool:
    url = S3_BASE + urllib.parse.quote(key, safe="/")
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(url, timeout=180) as r, dst.open("wb") as f:
                while True:
                    b = r.read(1 << 18)
                    if not b:
                        break
                    f.write(b)
            return True
        except Exception:
            time.sleep(1.5 * (2 ** attempt))
    return False


def process_one_vital(
    dataset: str,
    s3_key: str,
    out_root: Path,
    subject_map: dict[str, str],
    tmp_dir: Path,
    save_waveforms: bool = True,
) -> dict[str, object]:
    import vitaldb  # imported lazily inside burst CPU worker

    stem = Path(s3_key).stem
    meta_path = out_root / "meta" / f"{stem}.json"
    num_path = out_root / "num_1hz" / f"{stem}.npz"
    wav_path = out_root / "wav_125hz" / f"{stem}.npz"
    if meta_path.exists() and num_path.exists():
        return {"case_id": stem, "status": "skipped"}

    local_vital = tmp_dir / f"{stem}_{os.getpid()}.vital"
    try:
        if not _download_s3_to(s3_key, local_vital):
            return {"case_id": stem, "status": "download_error"}
        vf = vitaldb.VitalFile(str(local_vital))
        tracks = list(vf.get_track_names())
        dtstart = float(getattr(vf, "dtstart", 0.0) or 0.0)
        dtend = float(getattr(vf, "dtend", 0.0) or 0.0)
        dur_s = max(0, int(round(dtend - dtstart)))
        if dur_s < 60:
            return {"case_id": stem, "status": "too_short", "dur_s": dur_s}

        # 1. Extract 1 Hz numerics (BASE_NUMERIC_CHANNELS)
        num_arr = np.full((dur_s, len(BASE_NUMERIC_CHANNELS)), np.nan, dtype=np.float32)
        matched_num: dict[str, str] = {}
        for ci, ch in enumerate(BASE_NUMERIC_CHANNELS):
            trk = find_track(
                tracks,
                NUMERIC_TRACK_CANDIDATES[ch],
                allow_substring=(ch not in EXACT_ONLY_NUMERIC_CHANNELS),
            )
            if trk is None:
                continue
            vals = vf.to_numpy(trk, interval=1.0)
            if vals is None or len(vals) == 0:
                continue
            v1 = np.asarray(vals, dtype=np.float64).reshape(-1)
            k = min(dur_s, len(v1))
            # Apply hard physiological bounds immediately
            if ch in PHYS_BOUNDS:
                lo, hi = PHYS_BOUNDS[ch]
                v1 = np.where((v1 >= lo) & (v1 <= hi), v1, np.nan)
            num_arr[:k, ci] = v1[:k].astype(np.float32)
            matched_num[ch] = trk

        # 2. Extract 1 Hz drug infusion channels (VitalDB)
        drug_arr = None
        matched_drugs: dict[str, str] = {}
        if dataset == "vitaldb":
            drug_arr = np.full((dur_s, len(DRUG_CHANNELS)), np.nan, dtype=np.float32)
            for di, dch in enumerate(DRUG_CHANNELS):
                trk = find_track(tracks, DRUG_TRACK_CANDIDATES[dch])
                if trk is None:
                    continue
                vals = vf.to_numpy(trk, interval=1.0)
                if vals is None or len(vals) == 0:
                    continue
                v1 = np.asarray(vals, dtype=np.float64).reshape(-1)
                k = min(dur_s, len(v1))
                v1 = np.where(np.isfinite(v1) & (v1 >= 0.0) & (v1 <= 1e4), v1, np.nan)
                drug_arr[:k, di] = v1[:k].astype(np.float32)
                matched_drugs[dch] = trk

        # 3. Extract 125 Hz waveforms & causal 1 Hz morphology features
        fs_out = 125
        n_wav = dur_s * fs_out
        matched_wav: dict[str, str] = {}
        used_wav: set[str] = set()
        wav_raw: dict[str, np.ndarray] = {}
        for wch in ("ECG_II", "ECG_V5", "PPG", "ABP"):
            trk = find_track(tracks, WAVEFORM_TRACK_CANDIDATES[wch], exclude=used_wav)
            if trk is None:
                continue
            vals = vf.to_numpy(trk, interval=1.0 / fs_out)
            if vals is None or len(vals) == 0:
                continue
            v1 = np.asarray(vals, dtype=np.float64).reshape(-1)
            if np.mean(np.isfinite(v1)) < 0.02:
                continue
            wav_raw[wch] = v1
            matched_wav[wch] = trk
            used_wav.add(trk)

        # Causal 1 Hz morphology summary (backfills MAP/SBP/DBP if numeric track absent!)
        morph: dict[str, np.ndarray] = {}
        if "ABP" in wav_raw:
            abp_m = extract_abp_1hz_morphology(wav_raw["ABP"], dur_s, fs=fs_out)
            morph.update(abp_m)
            # Backfill missing numeric MAP/SBP/DBP ONLY where numeric track is NaN
            for num_k, wav_k in [("MAP", "ABP_mean_wav"), ("SBP", "ABP_sys_wav"), ("DBP", "ABP_dias_wav")]:
                ci = BASE_NUMERIC_CHANNELS.index(num_k)
                miss = ~np.isfinite(num_arr[:, ci])
                num_arr[miss, ci] = abp_m[wav_k][miss]
        if "PPG" in wav_raw:
            p_amp, p_sqi = extract_simple_wav_sqi(wav_raw["PPG"], dur_s, fs=fs_out)
            morph["PPG_amp"] = p_amp
            morph["PPG_sqi"] = p_sqi
        if "ECG_II" in wav_raw:
            _, e_sqi = extract_simple_wav_sqi(wav_raw["ECG_II"], dur_s, fs=fs_out)
            morph["ECG_sqi"] = e_sqi

        # Barcelona SICU merges invasive (ART/ABP) and cuff (NIBP) into BP_MEAN/SBP/DBP.
        # Disambiguate cleanly using presence of continuous BP_WAV waveform!
        bp_source = "invasive_abp" if ("ABP" in wav_raw or ("MAP" in matched_num and dataset != "barcelona")) else "none"
        if dataset == "barcelona" and "ABP" not in wav_raw:
            # No invasive arterial waveform -> BP_MEAN/SBP/DBP in Barcelona are NIBP cuff!
            for src_ch, dst_ch in [("MAP", "NIBP_MAP"), ("SBP", "NIBP_SBP"), ("DBP", "NIBP_DBP")]:
                si = BASE_NUMERIC_CHANNELS.index(src_ch)
                di = BASE_NUMERIC_CHANNELS.index(dst_ch)
                if np.any(np.isfinite(num_arr[:, si])):
                    num_arr[:, di] = num_arr[:, si]
                    num_arr[:, si] = np.nan
                    if src_ch in matched_num:
                        matched_num[dst_ch] = matched_num.pop(src_ch)
            if np.any(np.isfinite(num_arr[:, BASE_NUMERIC_CHANNELS.index("NIBP_MAP")])):
                bp_source = "nibp_cuff"
        elif bp_source == "none" and np.any(np.isfinite(num_arr[:, BASE_NUMERIC_CHANNELS.index("NIBP_MAP")])):
            bp_source = "nibp_cuff"

        has_bp_valid = int(np.sum(np.isfinite(num_arr[:, 0])))
        has_nibp_valid = int(np.sum(np.isfinite(num_arr[:, BASE_NUMERIC_CHANNELS.index("NIBP_MAP")])))
        has_hr_valid = int(np.sum(np.isfinite(num_arr[:, 3])))
        if has_bp_valid < 60 and has_nibp_valid < 10 and has_hr_valid < 60:
            return {"case_id": stem, "status": "no_bp_or_hr", "dur_s": dur_s}

        # Atomic save of 1 Hz numeric + morph + drugs
        (out_root / "num_1hz").mkdir(parents=True, exist_ok=True)
        (out_root / "meta").mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, np.ndarray] = {"num_1hz": num_arr}
        if drug_arr is not None and matched_drugs:
            save_dict["drugs_1hz"] = drug_arr
        for mk, mv in morph.items():
            save_dict[mk] = mv
        tmp_num = num_path.with_name(num_path.name + f".tmp.{os.getpid()}.npz")
        np.savez_compressed(tmp_num, **save_dict)
        tmp_num.replace(num_path)

        # Atomic save of compact 125 Hz int16 waveforms when ABP or (ECG+PPG) present
        saved_wav = False
        has_abp_wav = "ABP" in wav_raw
        has_ecg_ppg_wav = ("ECG_II" in wav_raw) and ("PPG" in wav_raw)
        if save_waveforms and (has_abp_wav or has_ecg_ppg_wav):
            q_mat = np.full((4, n_wav), INT16_MISSING, dtype=np.int16)
            for wi, wch in enumerate(("ECG_II", "ECG_V5", "PPG", "ABP")):
                if wch not in wav_raw:
                    continue
                arr = np.full(n_wav, np.nan, dtype=np.float64)
                k = min(n_wav, len(wav_raw[wch]))
                arr[:k] = wav_raw[wch][:k]
                if wch in ("ECG_II", "ECG_V5"):
                    arr = causal_ecg_hpf(arr, fs=float(fs_out), cutoff_hz=0.05)
                    q_mat[wi] = quantize_int16(arr, ECG_INT16_SCALE_MV)
                elif wch == "ABP":
                    arr = np.where((arr >= 5.0) & (arr <= 310.0), arr, np.nan)
                    q_mat[wi] = quantize_int16(arr, ABP_INT16_SCALE_MMHG)
                elif wch == "PPG":
                    # Causal per-record robust median/IQR normalization (saved scale in meta)
                    fin = arr[np.isfinite(arr)]
                    if len(fin) >= 125:
                        med = float(np.median(fin))
                        iqr = float(np.percentile(fin, 95) - np.percentile(fin, 5))
                        if iqr > 1e-6:
                            arr = (arr - med) / iqr
                            q_mat[wi] = quantize_int16(arr, PPG_INT16_SCALE_UNIT)
            (out_root / "wav_125hz").mkdir(parents=True, exist_ok=True)
            tmp_wav = wav_path.with_name(wav_path.name + f".tmp.{os.getpid()}.npz")
            np.savez_compressed(tmp_wav, wav_int16=q_mat)
            tmp_wav.replace(wav_path)
            saved_wav = True

        meta = {
            "dataset": dataset,
            "case_id": stem,
            "subject_id": subject_map.get(stem, f"{dataset}_{stem}"),
            "s3_key": s3_key,
            "license": "CC BY 4.0",
            "dur_s": dur_s,
            "dtstart": dtstart,
            "case_epoch_offset_s": dtstart - VITALDB_CASE_EPOCH if dataset == "vitaldb" else None,
            "bp_source": bp_source,
            "valid_map_s": has_bp_valid,
            "valid_nibp_map_s": has_nibp_valid,
            "valid_hr_s": has_hr_valid,
            "matched_num_tracks": matched_num,
            "matched_drug_tracks": matched_drugs,
            "matched_wav_tracks": matched_wav,
            "saved_wav_125hz": saved_wav,
        }
        tmp_meta = meta_path.with_name(meta_path.name + f".tmp.{os.getpid()}")
        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n")
        tmp_meta.replace(meta_path)
        return {"case_id": stem, "status": "ok", "dur_s": dur_s, "valid_map_s": has_bp_valid, "saved_wav": saved_wav}
    except Exception as e:
        return {"case_id": stem, "status": f"error:{e!r}"}
    finally:
        try:
            local_vital.unlink(missing_ok=True)
        except OSError:
            pass


def load_vitaldb_subject_map(out_root: Path) -> dict[str, str]:
    """Download VitalDB `clinical_data.csv` from S3 and build `{caseid -> subjectid}` map."""
    dst = out_root / "clinical_data.csv"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        _download_s3_to("vitaldb/1.0.0/clinical_data.csv", dst)
    smap: dict[str, str] = {}
    if dst.exists():
        with dst.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                cid = str(row.get("caseid", "")).strip()
                sid = str(row.get("subjectid", "")).strip()
                if cid and sid:
                    smap[cid] = f"vdb_s{sid}"
                    smap[cid.zfill(4)] = f"vdb_s{sid}"
    return smap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["vitaldb", "barcelona"], required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--no-waveforms", action="store_true")
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    prefix = "vitaldb/1.0.0/vital_files/" if args.dataset == "vitaldb" else "barcelona-sicu-signals/1.0.0/vitals/"
    keys_cache = args.out_root / f"s3_vital_keys_{args.dataset}.json"
    if keys_cache.exists():
        keys = json.loads(keys_cache.read_text())
    else:
        items = list_s3_objects(prefix)
        # Guard against temp/partial suffixes (regex match clean .vital only)
        pat = re.compile(r"\.vital$")
        keys = sorted(k for k, _ in items if pat.search(k))
        tmp_k = keys_cache.with_name(keys_cache.name + f".tmp.{os.getpid()}")
        tmp_k.write_text(json.dumps(keys))
        tmp_k.replace(keys_cache)

    subject_map = load_vitaldb_subject_map(args.out_root) if args.dataset == "vitaldb" else {}
    shard_keys = [k for i, k in enumerate(keys) if i % args.num_shards == args.shard_idx]
    if args.max_files is not None:
        shard_keys = shard_keys[: args.max_files]

    tmp_base = Path(os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or tempfile.gettempdir())
    tmp_dir = tmp_base / f"swinus_stream_{args.dataset}_{args.shard_idx}_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[stream_vital] dataset={args.dataset} shard={args.shard_idx}/{args.num_shards} "
        f"files={len(shard_keys)} tmp={tmp_dir} -> {args.out_root}",
        flush=True,
    )
    t0 = time.monotonic()
    stats = {"ok": 0, "skipped": 0, "other": 0, "error": 0, "saved_wav": 0}
    try:
        for i, key in enumerate(shard_keys, 1):
            res = process_one_vital(
                args.dataset, key, args.out_root, subject_map, tmp_dir, save_waveforms=not args.no_waveforms
            )
            st = str(res["status"])
            if st == "ok":
                stats["ok"] += 1
                if res.get("saved_wav"):
                    stats["saved_wav"] += 1
            elif st == "skipped":
                stats["skipped"] += 1
            elif st.startswith("error") or st == "download_error":
                stats["error"] += 1
            else:
                stats["other"] += 1
            if i % 10 == 0 or i == len(shard_keys):
                print(
                    f"  [{args.dataset} s{args.shard_idx}] {i}/{len(shard_keys)} {stats} "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        try:
            for p in tmp_dir.glob("*"):
                p.unlink(missing_ok=True)
            tmp_dir.rmdir()
        except OSError:
            pass

    shard_summary = {
        "dataset": args.dataset,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "files_assigned": len(shard_keys),
        "stats": stats,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (args.out_root / f"shard_{args.shard_idx:03d}_summary.json").write_text(
        json.dumps(shard_summary, indent=2) + "\n"
    )
    print(f"[stream_vital] DONE: {json.dumps(shard_summary)}", flush=True)


if __name__ == "__main__":
    main()
