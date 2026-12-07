"""Canonical WFDB extractor converting open PhysioNet and locally mirrored
waveform datasets into the EXACT same `stores/<dataset>/{num_1hz,wav_125hz,meta}`
format as VitalDB & Barcelona SICU!

Supported datasets:
  - mghdb            (250 ICU/OR/CathLab patients, 360 Hz invasive ABP + 3-lead ECG + CVP)
  - autonomic_aging  (1,121 adults 18-92 yrs, 1000 Hz continuous CNAP BP + 2-lead ECG)
  - auricle          (70 healthy + HF adults, 1000 Hz CNAP BP + ECG + dual PPG + HR/MAP/SBP/DBP)
  - slpdb            (16 OSA overnight patients, 250 Hz invasive ABP + ECG)
  - prcp             (10 tilt subjects, 250 Hz continuous BP + ECG)
  - mimic4wdb        (200 modern MIMIC-IV ICU records, 63 w/ invasive ABP + ECG + PPG)
  - charisdb         (13 TBI Neuro-ICU patients, 50 Hz invasive ABP + ECG)
  - scg_rhc_wearable (73 HF Cath Lab patients, invasive ART + chest ECG, once downloaded)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from scipy import signal

from swinus_rhythms.ingest.stream_vital import (
    causal_ecg_hpf,
    extract_abp_1hz_morphology,
    extract_simple_wav_sqi,
    quantize_int16,
)
from swinus_rhythms.schema import (
    ABP_INT16_SCALE_MMHG,
    BASE_NUMERIC_CHANNELS,
    ECG_INT16_SCALE_MV,
    INT16_MISSING,
    PHYS_BOUNDS,
    PPG_INT16_SCALE_UNIT,
)

# Canonical channel aliases across WFDB datasets (lowercase matched)
WFDB_ECG1_NAMES = ("ecg lead ii", "ii", "ecg_ii", "ecg1", "ecg", "lead ii", "mlii", "ecg lead i", "i")
WFDB_ECG2_NAMES = ("ecg lead v", "v", "v5", "ecg_v5", "ecg2", "ecg lead i", "i", "iii", "avr")
WFDB_PPG_NAMES = ("ppg_finger", "pleth", "ppg", "ppg_ear", "spo2")
WFDB_ABP_NAMES = ("art", "abp", "bp", "nibp", "radial", "femoral", "aorta", "ao")


def _match_sig(sig_names: list[str], candidates: tuple[str, ...], exclude: set[int] | None = None) -> int | None:
    exclude = exclude or set()
    low = [s.strip().lower() for s in sig_names]
    for cand in candidates:
        for i, nm in enumerate(low):
            if i not in exclude and nm == cand:
                return i
    for cand in candidates:
        if len(cand) < 3:
            continue
        for i, nm in enumerate(low):
            if i not in exclude and cand in nm:
                return i
    return None


def _causal_resample_to_125(x: np.ndarray, fs_in: float, fs_out: float = 125.0) -> np.ndarray:
    """Strictly causal anti-aliased resampling to 125 Hz (zero future leakage!)."""
    arr = np.asarray(x, dtype=np.float64)
    n_in = len(arr)
    if n_in < 10 or fs_in <= 0:
        return np.empty(0, dtype=np.float64)
    # Exact fast integer decimation for 1000 Hz (->8) and 250 Hz (->2) and 500 Hz (->4)
    ratio = fs_in / fs_out
    if abs(ratio - round(ratio)) < 1e-3 and round(ratio) >= 2:
        k = int(round(ratio))
        m = (n_in // k) * k
        with np.errstate(all="ignore"):
            return np.nanmean(arr[:m].reshape(-1, k), axis=1)
    if abs(fs_in - fs_out) < 0.25:
        return arr

    # General causal anti-alias LPF (only when downsampling) + linear interpolation
    fin = np.isfinite(arr)
    if not np.any(fin):
        return np.full(int(n_in * fs_out / fs_in), np.nan, dtype=np.float64)
    if fs_in > fs_out * 1.05:
        # Causal fill before SOS Butterworth LPF at 0.42 * fs_out (~52.5 Hz)
        filled = arr.copy()
        first = int(np.flatnonzero(fin)[0])
        filled[:first] = filled[first]
        # Vectorized forward-fill
        idx = np.where(fin, np.arange(n_in), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = filled[idx]
        sos = signal.butter(4, (0.42 * fs_out) / (0.5 * fs_in), btype="lowpass", output="sos")
        arr_f = signal.sosfilt(sos, filled)
        arr_f[~fin] = np.nan
    else:
        arr_f = arr

    dur_s = n_in / fs_in
    n_out = int(round(dur_s * fs_out))
    t_in = np.arange(n_in, dtype=np.float64) / fs_in
    t_out = np.arange(n_out, dtype=np.float64) / fs_out
    # Interpolate finite mask cleanly so NaN gaps stay NaN
    fin_f = np.isfinite(arr_f)
    if not np.any(fin_f):
        return np.full(n_out, np.nan, dtype=np.float64)
    vals = np.interp(t_out, t_in[fin_f], arr_f[fin_f])
    # Mask any output point whose nearest input sample was NaN
    nearest_in = np.clip(np.rint(t_out * fs_in).astype(np.int64), 0, n_in - 1)
    vals[~fin_f[nearest_in]] = np.nan
    return vals


def extract_causal_hr_from_abp(abp_125: np.ndarray, n_sec: int, fs: int = 125) -> np.ndarray:
    """Strictly causal 1-Hz HR estimated from trailing 6-second ABP systolic peaks."""
    hr = np.full(n_sec, np.nan, dtype=np.float32)
    x = np.asarray(abp_125, dtype=np.float64)
    k = min(len(x), n_sec * fs)
    if k < 3 * fs:
        return hr
    clean = np.where(np.isfinite(x[:k]) & (x[:k] >= 15.0) & (x[:k] <= 300.0), x[:k], np.nan)
    # Detect all peaks once on clean signal (peak at t depends only on ±0.24s around peak;
    # we only read peaks strictly <= s*fs - 0.3*fs when filling second s -> 100% causal!)
    filled = np.where(np.isfinite(clean), clean, 0.0)
    peaks, _ = signal.find_peaks(filled, distance=int(0.28 * fs), prominence=8.0)
    if len(peaks) < 3:
        return hr
    # Discard peaks adjacent to NaN
    good_pk = [p for p in peaks if np.isfinite(clean[p])]
    pk_arr = np.asarray(good_pk, dtype=np.int64)
    if len(pk_arr) < 3:
        return hr
    margin = int(0.30 * fs)
    for s in range(3, n_sec):
        t_hi = s * fs - margin
        t_lo = max(0, (s - 6) * fs)
        lo_i = int(np.searchsorted(pk_arr, t_lo, side="left"))
        hi_i = int(np.searchsorted(pk_arr, t_hi, side="right"))
        sub = pk_arr[lo_i:hi_i]
        if len(sub) >= 3:
            ibis = np.diff(sub) / float(fs)
            ibis = ibis[(ibis >= 0.25) & (ibis <= 2.4)]
            if len(ibis) >= 2:
                bpm = 60.0 / float(np.median(ibis))
                if 25.0 <= bpm <= 240.0:
                    hr[s] = np.float32(bpm)
    return hr


def _subject_id_for(dataset: str, rec_stem: str, rel_path: str) -> str:
    if dataset == "auricle":
        # NCC_3_1, NCC_3_2 -> auricle_NCC_3
        m = re.match(r"^(.+)_\d+$", rec_stem)
        return f"auricle_{m.group(1) if m else rec_stem}"
    if dataset == "slpdb":
        # slp01a, slp01b -> slpdb_slp01
        return f"slpdb_{re.sub(r'[a-zA-Z]+$', '', rec_stem)}"
    if dataset == "mimic4wdb":
        # waves/p100/p10014354/81739927/81739927 -> m4_p10014354
        m = re.search(r"(p\d{8})", rel_path)
        return f"m4_{m.group(1)}" if m else f"m4_{rec_stem}"
    if dataset == "cerebral_vasoreg_diabetes":
        # s0044DB -> cvd_s0044 (group multiple tilt/stand days per patient!)
        m = re.match(r"^(s\d+)", rec_stem, flags=re.IGNORECASE)
        return f"cvd_{m.group(1).lower()}" if m else f"cvd_{rec_stem}"
    return f"{dataset}_{rec_stem}"


def _license_and_bp_source(dataset: str) -> tuple[str, str]:
    mapping = {
        "mghdb": ("ODC-By 1.0", "invasive_abp"),
        "autonomic_aging": ("ODbL 1.0", "continuous_cnap"),
        "auricle": ("ODC-By 1.0", "continuous_cnap"),
        "slpdb": ("ODC-By 1.0", "invasive_abp"),
        "prcp": ("ODC-By 1.0", "continuous_cnap"),
        "mimic4wdb": ("ODbL 1.0", "invasive_abp"),
        "charisdb": ("ODC-By 1.0", "invasive_abp"),
        "scg_rhc_wearable": ("ODC-By 1.0", "invasive_abp"),
        "cerebral_vasoreg_diabetes": ("ODC-By 1.0", "continuous_cnap"),
    }
    return mapping.get(dataset, ("CC BY 4.0", "invasive_abp"))


def _discover_records(dataset: str, raw_root: Path) -> list[tuple[str, Path]]:
    """Return list of `(case_id, record_path_without_ext)` for a WFDB dataset."""
    out: list[tuple[str, Path]] = []
    if dataset == "mimic4wdb":
        # Each record dir in RECORDS contains `<stay_id>.hea` (multi-segment master header)
        rec_file = raw_root / "RECORDS"
        if rec_file.exists():
            for line in rec_file.read_text().splitlines():
                rel = line.strip().rstrip("/")
                if not rel:
                    continue
                d = raw_root / rel
                if d.is_dir():
                    for sub in sorted(d.iterdir()):
                        if sub.is_dir() and (sub / f"{sub.name}.hea").exists():
                            out.append((sub.name, sub / sub.name))
        return out

    rec_file = raw_root / "RECORDS"
    if rec_file.exists():
        for line in rec_file.read_text().splitlines():
            rel = line.strip()
            if not rel:
                continue
            p = raw_root / rel
            if p.with_suffix(".hea").exists():
                out.append((Path(rel).name, p))
            elif p.is_dir():
                for hea in sorted(p.glob("*.hea")):
                    out.append((hea.stem, hea.with_suffix("")))
    if not out:
        for hea in sorted(raw_root.rglob("*.hea")):
            # Skip sub-segments like *_0001.hea if master exists
            if re.search(r"_\d{4}$", hea.stem):
                continue
            out.append((hea.stem, hea.with_suffix("")))
    return out


def process_one_wfdb(
    dataset: str,
    case_id: str,
    rec_path: Path,
    raw_root: Path,
    out_root: Path,
    max_hours: float = 12.0,
) -> dict[str, Any]:
    import wfdb

    meta_path = out_root / "meta" / f"{case_id}.json"
    num_path = out_root / "num_1hz" / f"{case_id}.npz"
    wav_path = out_root / "wav_125hz" / f"{case_id}.npz"
    if meta_path.exists() and num_path.exists():
        return {"case_id": case_id, "status": "skipped"}

    try:
        hdr = wfdb.rdheader(str(rec_path))
        sig_names = list(getattr(hdr, "sig_name", None) or [])
        fs_in = float(getattr(hdr, "fs", 0.0) or 0.0)
        sig_len = int(getattr(hdr, "sig_len", 0) or 0)
        if not sig_names or fs_in <= 0:
            # For multi-segment master headers (MIMIC-IV), inspect first non-layout segment header
            segs = getattr(hdr, "seg_name", None) or []
            for sg in segs:
                if sg == "~" or sg.endswith("_layout"):
                    continue
                sh = wfdb.rdheader(str(rec_path.parent / sg))
                sig_names = list(getattr(sh, "sig_name", None) or [])
                if sig_names:
                    break
        if not sig_names or fs_in <= 0:
            return {"case_id": case_id, "status": "no_signals"}

        used: set[int] = set()
        idx_abp = _match_sig(sig_names, WFDB_ABP_NAMES, exclude=used)
        if idx_abp is not None:
            used.add(idx_abp)
        idx_ecg1 = _match_sig(sig_names, WFDB_ECG1_NAMES, exclude=used)
        if idx_ecg1 is not None:
            used.add(idx_ecg1)
        idx_ecg2 = _match_sig(sig_names, WFDB_ECG2_NAMES, exclude=used)
        if idx_ecg2 is not None:
            used.add(idx_ecg2)
        idx_ppg = _match_sig(sig_names, WFDB_PPG_NAMES, exclude=used)
        if idx_ppg is not None:
            used.add(idx_ppg)

        if idx_abp is None:
            return {"case_id": case_id, "status": "no_abp"}

        # Optional direct numeric channels (e.g., Auricle Heart_Rate, Mean_BP, Systolic_BP, Diastolic_BP, CVP)
        idx_hr_dir = _match_sig(sig_names, ("heart_rate", "hr"), exclude=used)
        idx_cvp_dir = _match_sig(sig_names, ("cvp",), exclude=used)

        want_ch = sorted({i for i in (idx_abp, idx_ecg1, idx_ecg2, idx_ppg, idx_hr_dir, idx_cvp_dir) if i is not None})
        want_names = [sig_names[i] for i in want_ch]
        sampto = min(sig_len, int(max_hours * 3600 * fs_in)) if sig_len > 0 else None

        rec = wfdb.rdrecord(
            str(rec_path),
            channel_names=want_names,
            sampto=sampto,
            smooth_frames=True,
        )
        p_sig = rec.p_signal
        if p_sig is None or len(p_sig) < int(60 * fs_in):
            return {"case_id": case_id, "status": "too_short"}

        rec_names = list(rec.sig_name)
        name_to_col = {nm: ci for ci, nm in enumerate(rec_names)}
        fs_eff = float(rec.fs)

        def get_125(orig_idx: int | None) -> np.ndarray | None:
            if orig_idx is None:
                return None
            nm = sig_names[orig_idx]
            if nm not in name_to_col:
                return None
            raw = p_sig[:, name_to_col[nm]]
            return _causal_resample_to_125(raw, fs_eff, fs_out=125.0)

        abp_125 = get_125(idx_abp)
        if abp_125 is None or len(abp_125) < 60 * 125:
            return {"case_id": case_id, "status": "short_abp"}
        ecg1_125 = get_125(idx_ecg1)
        ecg2_125 = get_125(idx_ecg2)
        ppg_125 = get_125(idx_ppg)

        fs_out = 125
        dur_s = len(abp_125) // fs_out
        if dur_s < 60:
            return {"case_id": case_id, "status": "too_short"}
        n_wav = dur_s * fs_out

        # Extract strictly causal 1 Hz ABP morphology & HR
        abp_m = extract_abp_1hz_morphology(abp_125[:n_wav], dur_s, fs=fs_out)
        num_arr = np.full((dur_s, len(BASE_NUMERIC_CHANNELS)), np.nan, dtype=np.float32)
        num_arr[:, 0] = abp_m["ABP_mean_wav"]
        num_arr[:, 1] = abp_m["ABP_sys_wav"]
        num_arr[:, 2] = abp_m["ABP_dias_wav"]

        # Direct HR if present, else strictly causal ABP-peak HR
        if idx_hr_dir is not None and sig_names[idx_hr_dir] in name_to_col:
            hr_raw = p_sig[:, name_to_col[sig_names[idx_hr_dir]]]
            step = max(1, int(round(fs_eff)))
            m_s = min(dur_s, len(hr_raw) // step)
            with np.errstate(all="ignore"):
                hr_1hz = np.nanmean(hr_raw[: m_s * step].reshape(m_s, step), axis=1)
            lo, hi = PHYS_BOUNDS["HR"]
            hr_1hz = np.where((hr_1hz >= lo) & (hr_1hz <= hi), hr_1hz, np.nan)
            num_arr[:m_s, 3] = hr_1hz.astype(np.float32)
        miss_hr = ~np.isfinite(num_arr[:, 3])
        if np.mean(miss_hr) > 0.2:
            hr_est = extract_causal_hr_from_abp(abp_125[:n_wav], dur_s, fs=fs_out)
            num_arr[miss_hr, 3] = hr_est[miss_hr]

        if idx_cvp_dir is not None and sig_names[idx_cvp_dir] in name_to_col:
            cvp_raw = p_sig[:, name_to_col[sig_names[idx_cvp_dir]]]
            step = max(1, int(round(fs_eff)))
            m_s = min(dur_s, len(cvp_raw) // step)
            with np.errstate(all="ignore"):
                cvp_1hz = np.nanmean(cvp_raw[: m_s * step].reshape(m_s, step), axis=1)
            lo, hi = PHYS_BOUNDS["CVP"]
            cvp_1hz = np.where((cvp_1hz >= lo) & (cvp_1hz <= hi), cvp_1hz, np.nan)
            num_arr[:m_s, 9] = cvp_1hz.astype(np.float32)

        valid_map_s = int(np.sum(np.isfinite(num_arr[:, 0])))
        valid_hr_s = int(np.sum(np.isfinite(num_arr[:, 3])))
        if valid_map_s < 60:
            return {"case_id": case_id, "status": "no_valid_abp", "valid_map_s": valid_map_s}

        morph: dict[str, np.ndarray] = dict(abp_m)
        if ppg_125 is not None:
            p_amp, p_sqi = extract_simple_wav_sqi(ppg_125[:n_wav], dur_s, fs=fs_out)
            morph["PPG_amp"] = p_amp
            morph["PPG_sqi"] = p_sqi
        if ecg1_125 is not None:
            _, e_sqi = extract_simple_wav_sqi(ecg1_125[:n_wav], dur_s, fs=fs_out)
            morph["ECG_sqi"] = e_sqi

        # Quantize 125 Hz int16 waveforms [ECG_II, ECG_V5, PPG, ABP]
        q_mat = np.full((4, n_wav), INT16_MISSING, dtype=np.int16)
        matched_wav: dict[str, str] = {"ABP": sig_names[idx_abp]}
        abp_c = np.where((abp_125[:n_wav] >= 5.0) & (abp_125[:n_wav] <= 310.0), abp_125[:n_wav], np.nan)
        q_mat[3] = quantize_int16(abp_c, ABP_INT16_SCALE_MMHG)

        for wi, (w_arr, orig_i, w_key) in enumerate(
            [(ecg1_125, idx_ecg1, "ECG_II"), (ecg2_125, idx_ecg2, "ECG_V5")]
        ):
            if w_arr is not None and orig_i is not None:
                arr_c = np.full(n_wav, np.nan, dtype=np.float64)
                k = min(n_wav, len(w_arr))
                arr_c[:k] = w_arr[:k]
                arr_c = causal_ecg_hpf(arr_c, fs=float(fs_out), cutoff_hz=0.05)
                q_mat[wi] = quantize_int16(arr_c, ECG_INT16_SCALE_MV)
                matched_wav[w_key] = sig_names[orig_i]

        if ppg_125 is not None and idx_ppg is not None:
            arr_p = np.full(n_wav, np.nan, dtype=np.float64)
            k = min(n_wav, len(ppg_125))
            arr_p[:k] = ppg_125[:k]
            fin = arr_p[np.isfinite(arr_p)]
            if len(fin) >= 125:
                med = float(np.median(fin))
                iqr = float(np.percentile(fin, 95) - np.percentile(fin, 5))
                if iqr > 1e-6:
                    q_mat[2] = quantize_int16((arr_p - med) / iqr, PPG_INT16_SCALE_UNIT)
                    matched_wav["PPG"] = sig_names[idx_ppg]

        (out_root / "num_1hz").mkdir(parents=True, exist_ok=True)
        (out_root / "wav_125hz").mkdir(parents=True, exist_ok=True)
        (out_root / "meta").mkdir(parents=True, exist_ok=True)

        tmp_num = num_path.with_name(num_path.name + f".tmp.{os.getpid()}.npz")
        np.savez_compressed(tmp_num, num_1hz=num_arr, **morph)
        tmp_num.replace(num_path)

        tmp_wav = wav_path.with_name(wav_path.name + f".tmp.{os.getpid()}.npz")
        np.savez_compressed(tmp_wav, wav_int16=q_mat)
        tmp_wav.replace(wav_path)

        lic, bp_src = _license_and_bp_source(dataset)
        rel_str = str(rec_path.relative_to(raw_root))
        meta = {
            "dataset": dataset,
            "case_id": case_id,
            "subject_id": _subject_id_for(dataset, case_id, rel_str),
            "rel_path": rel_str,
            "license": lic,
            "bp_source": bp_src,
            "orig_fs": fs_eff,
            "dur_s": dur_s,
            "valid_map_s": valid_map_s,
            "valid_nibp_map_s": 0,
            "valid_hr_s": valid_hr_s,
            "matched_wav_tracks": matched_wav,
            "saved_wav_125hz": True,
        }
        tmp_meta = meta_path.with_name(meta_path.name + f".tmp.{os.getpid()}")
        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n")
        tmp_meta.replace(meta_path)
        return {"case_id": case_id, "status": "ok", "dur_s": dur_s, "valid_map_s": valid_map_s}
    except Exception as e:
        return {"case_id": case_id, "status": f"error:{e!r}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-hours", type=float, default=12.0)
    args = ap.parse_args()

    recs = _discover_records(args.dataset, args.raw_root)
    print(f"[extract_wfdb] dataset={args.dataset} found={len(recs)} records in {args.raw_root}", flush=True)
    t0 = time.monotonic()
    stats = {"ok": 0, "skipped": 0, "other": 0, "error": 0}
    err_samples: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(process_one_wfdb, args.dataset, cid, rpath, args.raw_root, args.out_root, args.max_hours)
            for cid, rpath in recs
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            st = str(res["status"])
            if st == "ok":
                stats["ok"] += 1
            elif st == "skipped":
                stats["skipped"] += 1
            elif st.startswith("error"):
                stats["error"] += 1
                if len(err_samples) < 10:
                    err_samples.append(f"{res['case_id']}: {st}")
            else:
                stats["other"] += 1
            if idx % 50 == 0 or idx == len(recs):
                print(f"  [{args.dataset}] {idx}/{len(recs)} {stats} ({time.monotonic() - t0:.1f}s)", flush=True)

    summary = {
        "dataset": args.dataset,
        "records_discovered": len(recs),
        "stats": stats,
        "error_samples": err_samples,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "EXTRACT_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[extract_wfdb] DONE {args.dataset}: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
