"""Extract non-WFDB open continuous arterial BP + ECG/PPG ambulatory cohorts into canonical `stores/<dataset>/`.

Currently supports:
  - `erlangen_radar_tfm`: 30 awake adults × {Resting, Valsalva, TiltUp, TiltDown} (200 Hz CNAP BP + 2000 Hz 2-lead ECG, CC BY 4.0)
  - `bp_graphene_bioz`: Finapres continuous arterial BP + Finapres PPG during Handgrip & Cold Pressor BP surges (CC BY 4.0)
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import time
import zipfile
from typing import Any

import numpy as np
import scipy.io as sio

from swinus_rhythms.ingest.extract_wfdb_sets import _causal_resample_to_125, extract_causal_hr_from_abp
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
    PPG_INT16_SCALE_UNIT,
)


def _save_canonical_record(
    dataset: str,
    case_id: str,
    subject_id: str,
    bp_source: str,
    abp_125: np.ndarray,
    ecg1_125: np.ndarray | None,
    ecg2_125: np.ndarray | None,
    ppg_125: np.ndarray | None,
    out_root: Path,
) -> dict[str, Any]:
    fs_out = 125
    dur_s = len(abp_125) // fs_out
    if dur_s < 45:
        return {"case_id": case_id, "status": "too_short"}
    n_wav = dur_s * fs_out
    abp_w = abp_125[:n_wav].astype(np.float64)
    abp_m = extract_abp_1hz_morphology(abp_w, dur_s, fs=fs_out)
    valid_map_s = int(np.sum(np.isfinite(abp_m["ABP_mean_wav"])))
    if valid_map_s < 45:
        return {"case_id": case_id, "status": "low_valid_bp"}

    num_arr = np.full((dur_s, len(BASE_NUMERIC_CHANNELS)), np.nan, dtype=np.float32)
    num_arr[:, 0] = abp_m["ABP_mean_wav"]
    num_arr[:, 1] = abp_m["ABP_sys_wav"]
    num_arr[:, 2] = abp_m["ABP_dias_wav"]
    num_arr[:, 3] = extract_causal_hr_from_abp(abp_w, dur_s, fs=fs_out)
    valid_hr_s = int(np.sum(np.isfinite(num_arr[:, 3])))

    morph: dict[str, np.ndarray] = dict(abp_m)
    q_mat = np.full((4, n_wav), INT16_MISSING, dtype=np.int16)
    abp_c = np.where((abp_w >= 5.0) & (abp_w <= 310.0), abp_w, np.nan)
    q_mat[3] = quantize_int16(abp_c, ABP_INT16_SCALE_MMHG)

    has_ecg1 = has_ecg2 = has_ppg = False
    for wi, w_arr in enumerate((ecg1_125, ecg2_125)):
        if w_arr is not None and len(w_arr) >= fs_out * 10:
            arr_c = np.full(n_wav, np.nan, dtype=np.float64)
            k = min(n_wav, len(w_arr))
            arr_c[:k] = w_arr[:k]
            arr_c = causal_ecg_hpf(arr_c, fs=float(fs_out), cutoff_hz=0.05)
            q_mat[wi] = quantize_int16(arr_c, ECG_INT16_SCALE_MV)
            if wi == 0:
                _, morph["ECG_sqi"] = extract_simple_wav_sqi(arr_c, dur_s, fs=fs_out)
                has_ecg1 = bool(np.mean(np.isfinite(arr_c)) > 0.1)
            else:
                has_ecg2 = bool(np.mean(np.isfinite(arr_c)) > 0.1)

    if ppg_125 is not None and len(ppg_125) >= fs_out * 10:
        arr_p = np.full(n_wav, np.nan, dtype=np.float64)
        k = min(n_wav, len(ppg_125))
        arr_p[:k] = ppg_125[:k]
        p_amp, p_sqi = extract_simple_wav_sqi(arr_p, dur_s, fs=fs_out)
        morph["PPG_amp"] = p_amp
        morph["PPG_sqi"] = p_sqi
        fin = arr_p[np.isfinite(arr_p)]
        if len(fin) >= 125:
            med = float(np.median(fin))
            iqr = float(np.percentile(fin, 95) - np.percentile(fin, 5))
            if iqr > 1e-6:
                q_mat[2] = quantize_int16((arr_p - med) / iqr, PPG_INT16_SCALE_UNIT)
                has_ppg = True

    (out_root / "num_1hz").mkdir(parents=True, exist_ok=True)
    (out_root / "wav_125hz").mkdir(parents=True, exist_ok=True)
    (out_root / "meta").mkdir(parents=True, exist_ok=True)

    np.savez_compressed(out_root / "num_1hz" / f"{case_id}.npz", num_1hz=num_arr, **morph)
    np.savez_compressed(out_root / "wav_125hz" / f"{case_id}.npz", wav_int16=q_mat)
    meta = {
        "dataset": dataset,
        "case_id": case_id,
        "subject_id": subject_id,
        "license": "CC BY 4.0",
        "bp_source": bp_source,
        "orig_fs": 125.0,
        "dur_s": int(dur_s),
        "valid_map_s": valid_map_s,
        "valid_nibp_map_s": 0,
        "valid_hr_s": valid_hr_s,
        "has_ecg1": has_ecg1,
        "has_ecg2": has_ecg2,
        "has_ppg": has_ppg,
        "has_abp": True,
    }
    (out_root / "meta" / f"{case_id}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"case_id": case_id, "status": "ok", "dur_s": dur_s}


def extract_erlangen(raw_root: Path, out_root: Path) -> list[dict[str, Any]]:
    results = []
    for zpath in sorted(raw_root.glob("*.zip")):
        with zipfile.ZipFile(zpath) as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".mat"):
                    continue
                stem = Path(name).stem
                if (out_root / "meta" / f"{stem}.json").exists():
                    results.append({"case_id": stem, "status": "skipped"})
                    continue
                try:
                    m = sio.loadmat(io.BytesIO(zf.read(name)))
                    if "tfm_bp" not in m:
                        results.append({"case_id": stem, "status": "no_bp"})
                        continue
                    fs_bp = float(np.asarray(m.get("fs_bp", [[200.0]])).flat[0])
                    fs_ecg = float(np.asarray(m.get("fs_ecg", [[2000.0]])).flat[0])
                    abp_125 = _causal_resample_to_125(np.asarray(m["tfm_bp"]).reshape(-1), fs_bp, 125.0)
                    e1_125 = _causal_resample_to_125(np.asarray(m["tfm_ecg1"]).reshape(-1), fs_ecg, 125.0) if "tfm_ecg1" in m else None
                    e2_125 = _causal_resample_to_125(np.asarray(m["tfm_ecg2"]).reshape(-1), fs_ecg, 125.0) if "tfm_ecg2" in m else None
                    subj = re.match(r"^(GDN\d+)", stem)
                    sid = f"erlangen_{subj.group(1)}" if subj else f"erlangen_{stem}"
                    results.append(_save_canonical_record("erlangen_radar_tfm", stem, sid, "continuous_cnap", abp_125, e1_125, e2_125, None, out_root))
                except Exception as exc:
                    results.append({"case_id": stem, "status": f"err:{type(exc).__name__}"})
    return results


def _read_two_col_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 50:
        return np.empty(0), np.empty(0)
    return arr[:, 0], arr[:, 1]


def extract_graphene_bioz(raw_root: Path, out_root: Path) -> list[dict[str, Any]]:
    results = []
    for bp_csv in sorted(raw_root.rglob("*_finapresBP.csv")):
        rel = bp_csv.relative_to(raw_root)
        case_id = re.sub(r"[^A-Za-z0-9_]+", "_", str(rel).replace("_finapresBP.csv", ""))
        if (out_root / "meta" / f"{case_id}.json").exists():
            results.append({"case_id": case_id, "status": "skipped"})
            continue
        try:
            t_bp, v_bp = _read_two_col_csv(bp_csv)
            if len(t_bp) < 200:
                results.append({"case_id": case_id, "status": "too_short"})
                continue
            t0, t1 = float(t_bp[0]), float(t_bp[-1])
            dur = t1 - t0
            if dur < 45.0:
                results.append({"case_id": case_id, "status": "too_short"})
                continue
            t_grid = np.arange(0.0, dur, 1.0 / 125.0) + t0
            abp_125 = np.interp(t_grid, t_bp, v_bp)
            ppg_csv = bp_csv.with_name(bp_csv.name.replace("_finapresBP.csv", "_finapresPPG.csv"))
            ppg_125 = None
            if ppg_csv.exists():
                t_p, v_p = _read_two_col_csv(ppg_csv)
                if len(t_p) > 50:
                    ppg_125 = np.interp(t_grid, t_p, v_p)
            m_sub = re.search(r"(subject\d+)", str(rel), flags=re.IGNORECASE)
            sid = f"bioz_{m_sub.group(1).lower()}" if m_sub else f"bioz_{case_id}"
            results.append(_save_canonical_record("bp_graphene_bioz", case_id, sid, "continuous_finapres", abp_125, None, None, ppg_125, out_root))
        except Exception as exc:
            results.append({"case_id": case_id, "status": f"err:{type(exc).__name__}"})
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["erlangen_radar_tfm", "bp_graphene_bioz"], required=True)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.monotonic()
    res = extract_erlangen(args.raw_root, args.out_root) if args.dataset == "erlangen_radar_tfm" else extract_graphene_bioz(args.raw_root, args.out_root)
    counts: dict[str, int] = {}
    for r in res:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"[{args.dataset}] DONE total={len(res)} counts={counts} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
