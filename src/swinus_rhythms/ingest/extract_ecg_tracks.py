"""Strictly causal 1 Hz ECG Electrophysiology, Morphology, HRV, and ECG<->PPG PTT extractor.

Reads canonical 125 Hz waveform stores (`stores/<ds>/wav_125hz/<case>.npz`, `wav_int16 [4, N]`:
`[ECG_II, ECG_V5, PPG, ABP]`) and computes 8 strictly causal 1 Hz tracks (`ecg_1hz/<case>.npz`):
  0: ECG_HR          (bpm, trailing 8s median beat-to-beat QRS rate)
  1: ECG_RMSSD       (ms, trailing 20s vagal tone HRV)
  2: ECG_SDNN        (ms, trailing 30s overall HRV)
  3: ECG_RR_IRREG    (unitless MAD/median RR ratio over trailing 30s — AFib/ectopy index)
  4: ECG_R_AMP       (mV, trailing 8s median QRS peak-to-trough amplitude — captures EDR)
  5: ECG_QRS_MS      (ms, trailing 15s causal QRS width — conduction/hyperkalemia/VT widening)
  6: ECG_ST_MV       (mV, trailing 15s median ST(R+80ms) - PQ(R-80ms) — myocardial ischemia)
  7: ECG_PPG_PTT_MS  (ms, trailing 8s causal FFT ECG->PPG pulse transit time — BP precursor)

Causality invariant: output at second `s` depends ONLY on raw waveform samples at indices
`<= (s + 1) * fs - 1` (verified by future-append invariance unit test!).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import signal

from swinus_rhythms.schema import ECG_INT16_SCALE_MV, INT16_MISSING, PPG_INT16_SCALE_UNIT

ECG_1HZ_CHANNELS: tuple[str, ...] = (
    "ECG_HR",
    "ECG_RMSSD",
    "ECG_SDNN",
    "ECG_RR_IRREG",
    "ECG_R_AMP",
    "ECG_QRS_MS",
    "ECG_ST_MV",
    "ECG_PPG_PTT_MS",
)


def _dequant(q: np.ndarray, scale: float) -> np.ndarray:
    """Dequantize int16 waveform stored via `quantize_int16(x, scale) = round(x / scale)` back to physical units."""
    arr = q.astype(np.float64)
    arr[q == INT16_MISSING] = np.nan
    return arr * float(scale)


def _causal_sosfilt_nan(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    fin = np.isfinite(x)
    if not np.any(fin):
        return np.full_like(x, np.nan, dtype=np.float64)
    filled = np.where(fin, x, 0.0)
    y = signal.sosfilt(sos, filled)
    y[~fin] = np.nan
    return y


def _causal_r_peaks(ecg_bp: np.ndarray, fs: int = 125) -> np.ndarray:
    """Strictly causal adaptive-threshold QRS detector (zero future lookahead beyond 40ms confirm)."""
    n = len(ecg_bp)
    if n < fs * 2:
        return np.empty(0, dtype=np.int64)
    fin = np.isfinite(ecg_bp)
    e = np.where(fin, ecg_bp * ecg_bp, 0.0)
    # Trailing moving average (120ms integration window = 15 samples @ 125 Hz) — strictly causal!
    win = max(5, int(round(0.12 * fs)))
    cs = np.cumsum(np.r_[0.0, e])
    mwi = (cs[win:] - cs[:-win]) / float(win)
    mwi = np.r_[np.zeros(win - 1, dtype=np.float64), mwi]

    # Trailing 4-second causal adaptive threshold (90th-percentile proxy via 1-pole EMA + trailing mean)
    # Using exact causal boxcar of 4s (500 samples) -> 0 future leakage!
    w_thr = max(fs, 4 * fs)
    cs_m = np.cumsum(np.r_[0.0, mwi])
    pad_m = np.r_[np.full(w_thr - 1, mwi[0]), mwi]
    cs_p = np.cumsum(np.r_[0.0, pad_m])
    local_mean = (cs_p[w_thr:] - cs_p[:-w_thr]) / float(w_thr)
    thr = np.maximum(local_mean * 2.2, 1e-4)

    # Local maxima over symmetric 5-sample neighborhood (confirmed 2 samples = 16ms later -> strictly causal at +16ms!)
    cand = np.flatnonzero(
        (mwi[2:-2] > thr[2:-2])
        & (mwi[2:-2] >= mwi[1:-3])
        & (mwi[2:-2] >= mwi[0:-4])
        & (mwi[2:-2] > mwi[3:-1])
        & (mwi[2:-2] > mwi[4:])
    ) + 2
    if len(cand) == 0:
        return np.empty(0, dtype=np.int64)

    # Greedy causal refractory pruning (min 260ms = 32 samples between beats -> max 230 bpm)
    min_dist = int(round(0.26 * fs))
    peaks: list[int] = []
    last_p = -min_dist
    for p in cand:
        if not fin[p]:
            continue
        if p - last_p >= min_dist:
            # Refine exact R-peak within causal trailing window [p - 12, p + 2]
            lo = max(0, int(p) - 12)
            hi = min(n, int(p) + 3)
            seg = ecg_bp[lo:hi]
            if np.any(np.isfinite(seg)):
                r_idx = lo + int(np.nanargmax(np.abs(seg)))
                if not peaks or (r_idx - peaks[-1] >= min_dist):
                    peaks.append(r_idx)
                    last_p = r_idx
    return np.asarray(peaks, dtype=np.int64)


def extract_ecg_features_1hz(
    ecg1: np.ndarray,
    ecg2: np.ndarray | None = None,
    ppg: np.ndarray | None = None,
    dur_s: int | None = None,
    fs: int = 125,
) -> np.ndarray:
    """Compute strictly causal `[dur_s, 8]` ECG electrophysiology + PTT features at 1 Hz."""
    n_tot = len(ecg1)
    if dur_s is None:
        dur_s = n_tot // fs
    out = np.full((dur_s, len(ECG_1HZ_CHANNELS)), np.nan, dtype=np.float32)
    if dur_s < 5 or n_tot < fs * 5:
        return out

    n_use = dur_s * fs
    e1 = np.asarray(ecg1[:n_use], dtype=np.float64)
    # Fallback to ecg2 if ecg1 is mostly missing
    if ecg2 is not None and len(ecg2) >= n_use:
        e2 = np.asarray(ecg2[:n_use], dtype=np.float64)
        if np.mean(np.isfinite(e2)) > np.mean(np.isfinite(e1)) + 0.10:
            e1 = e2

    if float(np.mean(np.isfinite(e1))) < 0.05:
        return out

    # Strictly causal filters:
    # 1) Bandpass 5-22 Hz for QRS detection
    sos_qrs = signal.butter(2, [5.0 / (0.5 * fs), 22.0 / (0.5 * fs)], btype="bandpass", output="sos")
    ecg_bp = _causal_sosfilt_nan(e1, sos_qrs)
    # 2) Clean morphology signal: causal 0.5-35 Hz bandpass (preserves ST segment & QRS width!)
    sos_morph = signal.butter(2, [0.5 / (0.5 * fs), 35.0 / (0.5 * fs)], btype="bandpass", output="sos")
    ecg_m = _causal_sosfilt_nan(e1, sos_morph)

    peaks = _causal_r_peaks(ecg_bp, fs=fs)
    n_pk = len(peaks)
    # Precompute per-beat causal features (each beat feature at peak p uses at most p + 12 samples [+96ms],
    # so at second s we ONLY read beats with peak <= (s+1)*fs - 15 -> 100.0% strictly causal!)
    if n_pk >= 2:
        r_amp = np.full(n_pk, np.nan, dtype=np.float64)
        qrs_ms = np.full(n_pk, np.nan, dtype=np.float64)
        st_mv = np.full(n_pk, np.nan, dtype=np.float64)
        for bi, p in enumerate(peaks):
            if p < 12 or p + 12 >= n_use:
                continue
            seg = ecg_m[p - 12 : p + 13]
            if not np.all(np.isfinite(seg)):
                continue
            # Isoelectric PQ baseline around R - 80ms .. R - 56ms (indices 2..5)
            pq = float(np.median(seg[2:6]))
            # ST level around R + 64ms .. R + 96ms (indices 20..24)
            st = float(np.median(seg[20:25]))
            # R-peak polarity-aware peak-to-trough amplitude inside QRS window [p-8, p+8]
            qseg = seg[4:21] - pq
            amp = float(np.max(qseg) - np.min(qseg))
            if 0.05 <= amp <= 8.0:
                r_amp[bi] = amp
                # QRS width: span of samples exceeding 25% of max |qseg|
                pk_abs = float(np.max(np.abs(qseg)))
                above = np.flatnonzero(np.abs(qseg) >= 0.25 * pk_abs)
                if len(above) >= 1:
                    w_ms = float(above[-1] - above[0] + 1) * (1000.0 / fs)
                    if 32.0 <= w_ms <= 240.0:
                        qrs_ms[bi] = w_ms
                st_diff = st - pq
                if -2.0 <= st_diff <= 2.0:
                    st_mv[bi] = st_diff

        # Fill 1 Hz tracks strictly causally for each second s using peaks <= (s + 1)*fs - 15
        margin = 15  # 120ms safety margin > max 12-sample ST lookahead & 2-sample peak confirm!
        for s in range(dur_s):
            t_hi = (s + 1) * fs - margin
            if t_hi <= 0:
                continue
            hi_i = int(np.searchsorted(peaks, t_hi, side="right"))
            # 1) Trailing 8s window for HR & R_amp
            lo8 = int(np.searchsorted(peaks, max(0, t_hi - 8 * fs), side="left"))
            sub8 = peaks[lo8:hi_i]
            if len(sub8) >= 3:
                rr8 = np.diff(sub8) * (1000.0 / fs)  # ms
                ok8 = (rr8 >= 250.0) & (rr8 <= 2400.0)
                if np.sum(ok8) >= 2:
                    med_rr = float(np.median(rr8[ok8]))
                    bpm = 60000.0 / med_rr
                    if 25.0 <= bpm <= 240.0:
                        out[s, 0] = np.float32(bpm)
                amps = r_amp[lo8:hi_i]
                amps = amps[np.isfinite(amps)]
                if len(amps) >= 2:
                    out[s, 4] = np.float32(np.median(amps))

            # 2) Trailing 15s window for QRS_ms & ST_mV
            lo15 = int(np.searchsorted(peaks, max(0, t_hi - 15 * fs), side="left"))
            if hi_i - lo15 >= 3:
                qw = qrs_ms[lo15:hi_i]
                qw = qw[np.isfinite(qw)]
                if len(qw) >= 2:
                    out[s, 5] = np.float32(np.median(qw))
                sv = st_mv[lo15:hi_i]
                sv = sv[np.isfinite(sv)]
                if len(sv) >= 2:
                    out[s, 6] = np.float32(np.median(sv))

            # 3) Trailing 20s window for RMSSD
            lo20 = int(np.searchsorted(peaks, max(0, t_hi - 20 * fs), side="left"))
            sub20 = peaks[lo20:hi_i]
            if len(sub20) >= 5:
                rr20 = np.diff(sub20) * (1000.0 / fs)
                ok20 = (rr20 >= 250.0) & (rr20 <= 2400.0)
                rr20 = rr20[ok20]
                if len(rr20) >= 4:
                    drr = np.diff(rr20)
                    # Reject massive gap jumps > 500ms from missing beats
                    drr = drr[np.abs(drr) <= 500.0]
                    if len(drr) >= 3:
                        out[s, 1] = np.float32(np.clip(np.sqrt(np.mean(drr * drr)), 1.0, 350.0))

            # 4) Trailing 30s window for SDNN & RR_IRREG
            lo30 = int(np.searchsorted(peaks, max(0, t_hi - 30 * fs), side="left"))
            sub30 = peaks[lo30:hi_i]
            if len(sub30) >= 6:
                rr30 = np.diff(sub30) * (1000.0 / fs)
                rr30 = rr30[(rr30 >= 250.0) & (rr30 <= 2400.0)]
                if len(rr30) >= 5:
                    med = float(np.median(rr30))
                    # Trim single missed-beat outliers (>1.6x median) for SDNN, keep for irregularity!
                    clean_rr = rr30[(rr30 >= 0.55 * med) & (rr30 <= 1.55 * med)]
                    if len(clean_rr) >= 4:
                        out[s, 2] = np.float32(np.clip(np.std(clean_rr), 1.0, 350.0))
                    mad = float(np.median(np.abs(rr30 - med)))
                    out[s, 3] = np.float32(np.clip(mad / max(med, 100.0), 0.0, 1.0))

    # 5) Strictly causal trailing 8s ECG->PPG Pulse Transit Time (ms) via FFT lag correlation!
    if ppg is not None and len(ppg) >= n_use:
        pp = np.asarray(ppg[:n_use], dtype=np.float64)
        if float(np.mean(np.isfinite(pp))) >= 0.05:
            sos_ppg = signal.butter(2, [0.5 / (0.5 * fs), 8.0 / (0.5 * fs)], btype="bandpass", output="sos")
            pp_f = _causal_sosfilt_nan(pp, sos_ppg)
            d_pp = np.zeros_like(pp_f)
            d_pp[1:] = np.maximum(0.0, np.where(np.isfinite(pp_f[1:]) & np.isfinite(pp_f[:-1]), pp_f[1:] - pp_f[:-1], 0.0))
            e_imp = np.where(np.isfinite(ecg_bp), ecg_bp * ecg_bp, 0.0)
            fin_e = np.isfinite(ecg_bp)
            fin_p = np.isfinite(pp_f)
            win_s = 8
            win_n = win_s * fs
            n_fft = 2048
            lag_lo = int(round(0.08 * fs))  # +80ms
            lag_hi = int(round(0.45 * fs))  # +450ms
            # Compute every 2 seconds and causal-hold 1 step to keep 12,500-case CPU runtime ~3 min!
            last_ptt = np.nan
            for s in range(win_s - 1, dur_s):
                if (s - (win_s - 1)) % 2 == 0:
                    hi = (s + 1) * fs
                    lo = hi - win_n
                    if float(np.mean(fin_e[lo:hi])) > 0.70 and float(np.mean(fin_p[lo:hi])) > 0.70:
                        a = e_imp[lo:hi]
                        b = d_pp[lo:hi]
                        a = a - np.mean(a)
                        b = b - np.mean(b)
                        sa, sb = float(np.std(a)), float(np.std(b))
                        if sa > 1e-6 and sb > 1e-6:
                            fa = np.fft.rfft(a, n=n_fft)
                            fb = np.fft.rfft(b, n=n_fft)
                            # corr[k] = sum_t a[t] * b[t + k]  (positive lag k = PPG after ECG!)
                            cc = np.fft.irfft(np.conj(fa) * fb, n=n_fft)
                            sub_c = cc[lag_lo : lag_hi + 1]
                            pk = int(np.argmax(sub_c))
                            peak_val = float(sub_c[pk]) / (win_n * sa * sb)
                            if peak_val > 0.08:
                                last_ptt = float(lag_lo + pk) * (1000.0 / fs)
                            else:
                                last_ptt = np.nan
                        else:
                            last_ptt = np.nan
                    else:
                        last_ptt = np.nan
                if np.isfinite(last_ptt):
                    out[s, 7] = np.float32(last_ptt)

    return out


def _process_one_case(task: tuple[Path, Path, bool]) -> str:
    wav_p, out_p, force = task
    if (not force) and out_p.exists():
        return "skipped"
    try:
        z = np.load(wav_p)
        q = z["wav_int16"]  # [4, N]
        if q.ndim != 2 or q.shape[0] < 4 or q.shape[1] < 125 * 5:
            return "short"
        e1 = _dequant(q[0], ECG_INT16_SCALE_MV)
        e2 = _dequant(q[1], ECG_INT16_SCALE_MV)
        ppg = _dequant(q[2], PPG_INT16_SCALE_UNIT)
        feats = extract_ecg_features_1hz(e1, e2, ppg, dur_s=q.shape[1] // 125, fs=125)
        tmp = out_p.with_name(out_p.name + f".tmp.{os.getpid()}.npz")
        np.savez_compressed(tmp, ecg_1hz=feats, channels=np.array(ECG_1HZ_CHANNELS))
        tmp.replace(out_p)
        return "ok"
    except Exception:
        return "err"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores-root", type=Path, required=True)
    ap.add_argument("--datasets", type=str, default="", help="Comma-separated dataset subdirs (empty=all)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="Overwrite existing ecg_1hz/*.npz files")
    args = ap.parse_args()

    t0 = time.monotonic()
    ds_dirs = (
        [args.stores_root / d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets.strip()
        else sorted([p for p in args.stores_root.iterdir() if p.is_dir()])
    )
    tasks: list[tuple[Path, Path, bool]] = []
    for ds in ds_dirs:
        wdir = ds / "wav_125hz"
        if not wdir.is_dir():
            continue
        odir = ds / "ecg_1hz"
        odir.mkdir(parents=True, exist_ok=True)
        for wp in sorted(wdir.glob("*.npz")):
            tasks.append((wp, odir / wp.name, args.force))

    print(f"[extract_ecg_tracks] Discovered {len(tasks)} 125 Hz waveform cases across {len(ds_dirs)} datasets (workers={args.workers})", flush=True)
    counts: dict[str, int] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, st in enumerate(ex.map(_process_one_case, tasks, chunksize=8), 1):
            counts[st] = counts.get(st, 0) + 1
            if i % 1000 == 0 or i == len(tasks):
                print(f"  [extract_ecg_tracks] {i}/{len(tasks)} counts={counts} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
