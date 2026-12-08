"""Build `unified_v4_causal` — Zero-Leakage 44-Channel Multimodal Hemodynamic + ECG + Causal
Intervention / Anesthesia / Vasopressor / Ventilator / Perfusion Store for `Swinus Rhythms HAM-v2`.

Preserves 100% EXACT `unified_v2` / `unified_v3_ham` patient split assignments (`assign_patient_splits`,
order-independent BLAKE2b hash with seed=2026), runs full cross-split & cross-dataset waveform
fingerprint deduplication (including MIMIC-III vs locked `ext_mimic4`), keeps `test_locked=True`,
and outputs `store_10s/` & `store_1m/` (`[T, 44]` float32):
   0..15: MAP, SBP, DBP, HR, SpO2, PR, RESP, EtCO2, Temp, CVP, NIBP_MAP, NIBP_SBP, NIBP_DBP, ABP_dpdt_max, ABP_ppv, PPG_amp
  16..23: ECG_HR, ECG_RMSSD, ECG_SDNN, ECG_RR_IRREG, ECG_R_AMP, ECG_QRS_MS, ECG_ST_MV, ECG_PPG_PTT_MS
  24..43: DRUG_PROPOFOL_RATE, DRUG_PROPOFOL_CT, DRUG_REMI_RATE, DRUG_REMI_CT, ANES_MAC,
          ANES_INSP_AGENT, ANES_EXP_AGENT, DRUG_VASOPRESSOR, DRUG_VASODILATOR, DRUG_ROC_RATE,
          BIS, BIS_SR, VENT_PEEP, VENT_PIP, VENT_TV, VENT_FIO2, CO_LMIN, SVV_PCT,
          PLETH_PERF_INDEX, ICP_MEAN
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from swinus_rhythms.ingest.build_unified_ham import HAM_24_CHANNELS, HAM_EXTRA_MULTISPLIT
from swinus_rhythms.ingest.build_unified_store import (
    EXTERNAL_ZEROSHOT_DATASETS,
    INTERNAL_MULTISPLIT_DATASETS,
    _downsample_causal,
)
from swinus_rhythms.ingest.stream_causal_extra import CAUSAL_20_CHANNELS, CAUSAL_BOUNDS
from swinus_rhythms.schema import BASE_NUMERIC_CHANNELS, clean_multivariate_vitals
from swinus_rhythms.splits import (
    assert_disjoint_records,
    assign_patient_splits,
    detect_fingerprint_overlaps,
    waveform_fingerprints,
)

HAM_44_CHANNELS: tuple[str, ...] = (*HAM_24_CHANNELS, *CAUSAL_20_CHANNELS)
N_HAM44_CH = len(HAM_44_CHANNELS)


def _load_one_store_case(task: tuple[str, Path, Path, Path, Path]) -> dict[str, Any] | None:
    ds_name, meta_p, num_p, ecg_p, causal_p = task
    try:
        meta = json.loads(meta_p.read_text())
        z = np.load(num_p)
        base = z["num_1hz"].astype(np.float32)  # [T, 13]
        T = len(base)
        if T < 60:
            return None
        base, _ = clean_multivariate_vitals(base, BASE_NUMERIC_CHANNELS)

        full = np.full((T, N_HAM44_CH), np.nan, dtype=np.float32)
        full[:, :13] = base
        for ci, k in [(13, "ABP_dpdt_max"), (14, "ABP_ppv"), (15, "PPG_amp")]:
            if k in z:
                v = z[k].astype(np.float32).reshape(-1)
                m = min(T, len(v))
                full[:m, ci] = v[:m]

        if ecg_p.exists():
            ze = np.load(ecg_p)
            ef = ze["ecg_1hz"].astype(np.float32)
            m = min(T, len(ef))
            full[:m, 16:24] = ef[:m, :8]

        # Fill 20 causal tracks from `causal_1hz/<case>.npz`, falling back to `drugs_1hz` in num_1hz!
        if causal_p.exists():
            zc = np.load(causal_p)
            cf = zc["causal_1hz"].astype(np.float32)
            m = min(T, len(cf))
            full[:m, 24:44] = cf[:m, :20]
        elif "drugs_1hz" in z:
            # Fallback mapping from stream_vital DRUG_CHANNELS (9 ch):
            # [PPF20_RATE, RFTN20_RATE, NEPI_RATE, PHEN_RATE, EPH_RATE, EXP_SEVO, EXP_DES, EXP_ISO, MAC]
            dr = z["drugs_1hz"].astype(np.float32)
            m = min(T, len(dr))
            full[:m, 24] = dr[:m, 0]  # DRUG_PROPOFOL_RATE
            full[:m, 26] = dr[:m, 1]  # DRUG_REMI_RATE
            full[:m, 28] = dr[:m, 8]  # ANES_MAC
            vp = np.nansum(dr[:m, 2:5], axis=1)
            has_vp = np.any(np.isfinite(dr[:m, 2:5]), axis=1)
            full[:m, 31] = np.where(has_vp, vp, np.nan)
            exp_ag = np.where(
                np.isfinite(dr[:m, 5]), dr[:m, 5],
                np.where(np.isfinite(dr[:m, 6]), dr[:m, 6] / 3.0, dr[:m, 7] * 1.7),
            )
            full[:m, 30] = exp_ag

        # Clean bounds on causal channels
        for ci, ch in enumerate(CAUSAL_20_CHANNELS):
            lo, hi = CAUSAL_BOUNDS[ch]
            v = full[:, 24 + ci]
            full[:, 24 + ci] = np.where(np.isfinite(v) & (v >= lo) & (v <= hi), v, np.nan)

        valid_map = int(np.sum(np.isfinite(full[:, 0])))
        valid_nibp = int(np.sum(np.isfinite(full[:, 10])))
        valid_ecg_hr = int(np.sum(np.isfinite(full[:, 16])))
        if max(valid_map, valid_nibp, valid_ecg_hr) < 60:
            return None

        arr_10s = _downsample_causal(full, 10)
        arr_1m = _downsample_causal(full, 60)
        fps = waveform_fingerprints(arr_1m[:, 0], arr_1m[:, 3], window_steps=60, stride_steps=30) if len(arr_1m) >= 60 else set()
        valid_causal = int(np.sum(np.any(np.isfinite(arr_10s[:, 24:44]), axis=1)))

        return {
            "record_key": f"{ds_name}/{meta_p.stem}",
            "dataset": ds_name,
            "subject_id": str(meta.get("subject_id", f"{ds_name}_{meta_p.stem}")),
            "bp_source": str(meta.get("bp_source", "unknown")),
            "license": str(meta.get("license", "unknown")),
            "dur_s": T,
            "fps": fps,
            "arr_10s": arr_10s,
            "arr_1m": arr_1m,
            "valid_causal_10s": valid_causal,
        }
    except Exception:
        return None


_M3_COL_MAP: dict[int, tuple[str, ...]] = {
    0: ("ABP MEAN", "ART MEAN", "ABPM", "ARTM"),
    1: ("ABP SYS", "ART SYS", "ABPS", "ARTS"),
    2: ("ABP DIAS", "ART DIAS", "ABPD", "ARTD"),
    3: ("HR",),
    4: ("SPO2", "%SPO2"),
    5: ("PULSE",),
    6: ("RESP", "RR"),
    7: ("ETCO2",),
    8: ("TEMP", "TBLOOD"),
    9: ("CVP",),
    10: ("NBP MEAN", "NBPM"),
    11: ("NBP SYS", "NBPS"),
    12: ("NBP DIAS", "NBPD"),
    43: ("ICP",),
}


def _load_one_mimic3_hea(hea_path: Path) -> dict[str, Any] | None:
    try:
        import wfdb

        rec_no_ext = str(hea_path.with_suffix(""))
        rd = wfdb.rdrecord(rec_no_ext)
        fs = float(getattr(rd, "fs", 1.0) or 1.0)
        sig = rd.p_signal
        names = [str(s).strip().upper() for s in (rd.sig_name or [])]
        if sig is None or sig.ndim != 2 or len(sig) < 60:
            return None
        # Resample to 1 Hz if fs != 1.0 (handles 1 Hz directly, skips <0.5 Hz)
        if fs < 0.5:
            return None
        if abs(fs - 1.0) > 0.05:
            step = max(1, int(round(fs)))
            sig = sig[::step]
        T = len(sig)
        if T < 600:  # >=10 min ICU stay
            return None
        # Cap extreme multi-week records to 72h (259,200s) to keep RAM bounded
        if T > 259200:
            sig = sig[:259200]
            T = 259200

        base = np.full((T, 13), np.nan, dtype=np.float32)
        icp = np.full(T, np.nan, dtype=np.float32)
        for ci, aliases in _M3_COL_MAP.items():
            for a in aliases:
                if a in names:
                    j = names.index(a)
                    v = sig[:, j].astype(np.float32)
                    if ci < 13:
                        base[:, ci] = v
                    else:
                        icp = np.where(np.isfinite(v) & (v >= -15.0) & (v <= 120.0), v, np.nan)
                    break

        base, _ = clean_multivariate_vitals(base, BASE_NUMERIC_CHANNELS)
        valid_map = int(np.sum(np.isfinite(base[:, 0])))
        if valid_map < 300:
            return None

        full = np.full((T, N_HAM44_CH), np.nan, dtype=np.float32)
        full[:, :13] = base
        full[:, 43] = icp
        arr_10s = _downsample_causal(full, 10)
        arr_1m = _downsample_causal(full, 60)
        fps = waveform_fingerprints(arr_1m[:, 0], arr_1m[:, 3], window_steps=60, stride_steps=30) if len(arr_1m) >= 60 else set()

        # Subject ID is folder name e.g. p000020 -> mimic3_p000020
        subj = hea_path.parent.name
        return {
            "record_key": f"mimic3_1hz/{hea_path.stem}",
            "dataset": "mimic3_1hz",
            "subject_id": f"mimic3_{subj}",
            "bp_source": "invasive_abp",
            "license": "ODbL 1.0",
            "dur_s": T,
            "fps": fps,
            "arr_10s": arr_10s,
            "arr_1m": arr_1m,
            "valid_causal_10s": int(np.sum(np.isfinite(arr_10s[:, 43]))),
        }
    except Exception:
        return None


def _pack_numeric_cadence(
    cases_by_split: dict[str, list[dict[str, Any]]],
    arr_key: str,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for split, items in sorted(cases_by_split.items()):
        valid_items = [it for it in items if len(it[arr_key]) >= 10]
        if not valid_items:
            continue
        offsets = [0]
        chunks = []
        records = []
        for idx, it in enumerate(valid_items):
            a = it[arr_key]
            chunks.append(a)
            offsets.append(offsets[-1] + len(a))
            records.append({
                "idx": idx,
                "record_key": it["record_key"],
                "dataset": it["dataset"],
                "subject_id": it["subject_id"],
                "bp_source": it["bp_source"],
                "license": it["license"],
                "n_steps": int(len(a)),
                "valid_map_steps": int(np.sum(np.isfinite(a[:, 0]))),
                "valid_ecg_hr_steps": int(np.sum(np.isfinite(a[:, 16]))),
                "valid_st_steps": int(np.sum(np.isfinite(a[:, 22]))),
                "valid_causal_steps": int(np.sum(np.any(np.isfinite(a[:, 24:44]), axis=1))),
            })
        series = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        np.save(out_dir / f"series_{split}.npy", series)
        np.save(out_dir / f"offsets_{split}.npy", np.asarray(offsets, dtype=np.int64))
        (out_dir / f"records_{split}.json").write_text(json.dumps(records, indent=2) + "\n")
        summary[split] = {
            "n_records": len(records),
            "n_steps": int(len(series)),
            "n_channels": int(series.shape[1]),
            "n_with_causal": int(sum(1 for r in records if r["valid_causal_steps"] >= 10)),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mimic3-dir", type=Path, default=None, help="Optional MIMIC-III matched 1 Hz WFDB dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    allowed_internal = INTERNAL_MULTISPLIT_DATASETS | HAM_EXTRA_MULTISPLIT | {"mimic3_1hz"}

    tasks: list[tuple[str, Path, Path, Path, Path]] = []
    for ds_dir in sorted(args.stores_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        if ds not in allowed_internal and ds not in EXTERNAL_ZEROSHOT_DATASETS:
            continue
        mdir, ndir, edir, cdir = ds_dir / "meta", ds_dir / "num_1hz", ds_dir / "ecg_1hz", ds_dir / "causal_1hz"
        if not mdir.is_dir() or not ndir.is_dir():
            continue
        for mp in sorted(mdir.glob("*.json")):
            np_f = ndir / f"{mp.stem}.npz"
            if np_f.exists():
                tasks.append((ds, mp, np_f, edir / f"{mp.stem}.npz", cdir / f"{mp.stem}.npz"))

    print(f"[build_unified_causal] Loading {len(tasks)} core cases (workers={args.workers})...", flush=True)
    loaded: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_load_one_store_case, tasks, chunksize=16), 1):
            if res is not None:
                loaded.append(res)
            if i % 2000 == 0 or i == len(tasks):
                print(f"  core loaded {len(loaded)}/{i} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Optional MIMIC-III matched 1 Hz ICU records
    if args.mimic3_dir is not None and args.mimic3_dir.is_dir():
        heas = sorted(args.mimic3_dir.rglob("*.hea"))
        print(f"[build_unified_causal] Loading {len(heas)} MIMIC-III matched 1 Hz records...", flush=True)
        n_m3 = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(_load_one_mimic3_hea, heas, chunksize=8), 1):
                if res is not None:
                    loaded.append(res)
                    n_m3 += 1
                if i % 500 == 0 or i == len(heas):
                    print(f"  mimic3 loaded {n_m3}/{i} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Order-independent deterministic patient splits (EXACTLY preserves unified_v2 / unified_v3_ham splits!)
    internal_subjs = sorted({it["subject_id"] for it in loaded if it["dataset"] in allowed_internal})
    subj_split = assign_patient_splits(internal_subjs, seed=args.seed)

    cases_by_split: dict[str, list[dict[str, Any]]] = {}
    for it in loaded:
        ds = it["dataset"]
        sp = EXTERNAL_ZEROSHOT_DATASETS[ds] if ds in EXTERNAL_ZEROSHOT_DATASETS else subj_split[it["subject_id"]]
        cases_by_split.setdefault(sp, []).append(it)

    assert_disjoint_records(
        [it["subject_id"] for it in cases_by_split.get("train", [])],
        [it["subject_id"] for it in cases_by_split.get("val", [])],
        [it["subject_id"] for it in cases_by_split.get("test", [])],
    )

    # Dual-fingerprint zero-leakage deduplication across ALL splits (incl. MIMIC-III vs ext_mimic4!)
    fp_by_split = {
        sp: {it["record_key"]: it["fps"] for it in items if it["fps"]}
        for sp, items in cases_by_split.items()
    }
    leak_audit: dict[str, Any] = {}
    quarantine: set[str] = set()
    train_fps = fp_by_split.get("train", {})
    for sp, sp_fps in fp_by_split.items():
        if sp == "train" or not sp_fps:
            continue
        prot_set: set[bytes] = set()
        for s_set in sp_fps.values():
            prot_set.update(s_set)
        ov = detect_fingerprint_overlaps(train_fps, prot_set)
        leak_audit[f"train_vs_{sp}"] = len(ov)
        quarantine.update(ov.keys())

    val_fps = fp_by_split.get("val", {})
    quarantine_val: set[str] = set()
    for sp, sp_fps in fp_by_split.items():
        if sp in ("train", "val") or not sp_fps:
            continue
        prot_set = set()
        for s_set in sp_fps.values():
            prot_set.update(s_set)
        ov_v = detect_fingerprint_overlaps(val_fps, prot_set)
        leak_audit[f"val_vs_{sp}"] = len(ov_v)
        quarantine_val.update(ov_v.keys())

    if quarantine:
        cases_by_split["train"] = [it for it in cases_by_split.get("train", []) if it["record_key"] not in quarantine]
    if quarantine_val:
        cases_by_split["val"] = [it for it in cases_by_split.get("val", []) if it["record_key"] not in quarantine_val]
    print(f"[build_unified_causal] Leakage audit: {leak_audit} (quarantined_train={len(quarantine)}, val={len(quarantine_val)})", flush=True)

    pack_10s = _pack_numeric_cadence(cases_by_split, "arr_10s", args.out_dir / "store_10s")
    pack_1m = _pack_numeric_cadence(cases_by_split, "arr_1m", args.out_dir / "store_1m")

    # Channel coverage audit on train 10s
    tr_s = np.load(args.out_dir / "store_10s" / "series_train.npy", mmap_mode="r")
    cov_pct = {
        HAM_44_CHANNELS[c]: round(100.0 * float(np.mean(np.isfinite(tr_s[::10, c]))), 2)
        for c in range(N_HAM44_CH)
    }

    manifest = {
        "schema_version": "unified_v4_causal",
        "test_locked": True,
        "seed": args.seed,
        "n_channels": N_HAM44_CH,
        "channels_44": list(HAM_44_CHANNELS),
        "split_counts": {sp: len(v) for sp, v in sorted(cases_by_split.items())},
        "leakage_audit": leak_audit,
        "quarantined_train": sorted(quarantine),
        "quarantined_val": sorted(quarantine_val),
        "pack_10s": pack_10s,
        "pack_1m": pack_1m,
        "train_10s_channel_coverage_pct": cov_pct,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[build_unified_causal] DONE in {time.monotonic() - t0:.1f}s! split_counts={manifest['split_counts']}", flush=True)
    print(f"[build_unified_causal] Causal coverage (% of 10s train ticks): { {k: v for k, v in cov_pct.items() if k in CAUSAL_20_CHANNELS} }", flush=True)


if __name__ == "__main__":
    main()
