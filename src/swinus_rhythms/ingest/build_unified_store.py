"""Build unified, zero-leakage multi-cadence + 125 Hz waveform stores for `swinus-*`.

Reads all canonical per-case stores (`stores/<dataset>/{num_1hz,wav_125hz,meta}`) and builds:
  1. `splits_manifest.json` (`test_locked=True`!):
     - Internal multi-split training/val/test cohorts grouped strictly by `subject_id`:
       * `vitaldb`          (OR surgery Korea: invasive ABP + NIBP + ECG + PPG + drugs)
       * `barcelona`        (EU SICU Spain: invasive ABP + NIBP + ECG + PPG; fingerprint-checked)
       * `mimic3_1hz`       (US ICU BIDMC: 1-Hz HR+ABP, when present)
       * `autonomic_aging`  (Germany lifespan 18-92 CNAP + ECG)
       * `slpdb`, `prcp`    (Sleep OSA invasive ABP, Tilt CNAP)
     - 100% ZERO-SHOT EXTERNAL HELD-OUT COHORTS (NEVER trained on!):
       * `ext_mghdb`        (MGH Boston ICU/OR/CathLab, 250 pts)
       * `ext_mimic4`       (Modern US ICU MIMIC-IV WDB, fingerprint-checked vs MIMIC-III)
       * `ext_auricle`      (Canada Healthy + Heart Failure CNAP + ECG + dual PPG)
       * `ext_charis`       (RWJMC Severe TBI Neuro-ICU)
       * `ext_scg_rhc`      (US Cardiac Cath Lab Heart Failure, when present)
  2. Automated Zero-Leakage Waveform-Fingerprint Audit (`leakage_audit.json`):
     - Dual exact (0.5 mmHg) + coarse (2.0 mmHg 5-step median) fingerprint checks across
       `train` vs `val`, `train` vs `test`, and `train` vs every `ext_*` cohort.
     - Automatically quarantines any duplicate/overlapping record out of `train`!
  3. Mmap-ready packed multi-cadence numeric stores (`16` canonical channels):
     - `store_10s/` (10-second bins: real-time OR/ICU hypotension & multi-vital forecasting)
     - `store_1m/`  (1-minute bins: multi-hour ICU/ward hemodynamic forecasting)
     - `store_1hz/` (1-second bins: surgical/rapid beat-level forecasting)
  4. Mmap-ready 125 Hz synchronized waveform chunk store (`wav_125hz/`):
     - High-SQI 30-second 125 Hz chunks `[N, 4, 3750]` int16 (`[ECG_II, ECG_V5, PPG, ABP]`)
       + aligned 1-Hz targets `[N, 30, 4]` (`[MAP, SBP, DBP, HR]`)
       + same-case historical anchor pointers (`anchor_idx`, `dt_anchor_s` in 60s..1800s)
       for BOTH Tier-1 `swinus-jepa` SALT pretraining AND Mode 2 Cuff-Anchored ECG+PPG -> BP!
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

from swinus_rhythms.schema import (
    BASE_NUMERIC_CHANNELS,
    INT16_MISSING,
    clean_multivariate_vitals,
)
from swinus_rhythms.splits import (
    assign_patient_splits,
    detect_fingerprint_overlaps,
    waveform_fingerprints,
)

# 16 canonical packed numeric channels across store_1hz / store_10s / store_1m
PACKED_CHANNELS: tuple[str, ...] = (
    *BASE_NUMERIC_CHANNELS,  # 0..12: MAP, SBP, DBP, HR, SpO2, PR, RESP, EtCO2, Temp, CVP, NIBP_MAP, NIBP_SBP, NIBP_DBP
    "ABP_dpdt_max",          # 13
    "ABP_ppv",               # 14
    "PPG_amp",               # 15
)

INTERNAL_MULTISPLIT_DATASETS = frozenset({
    "vitaldb",
    "barcelona",
    "mimic3_1hz",
    "autonomic_aging",
    "slpdb",
    "prcp",
    "cerebral_vasoreg_diabetes",
    "erlangen_radar_tfm",
    "bp_graphene_bioz",
})

EXTERNAL_ZEROSHOT_DATASETS = {
    "mghdb": "ext_mghdb",
    "mimic4wdb": "ext_mimic4",
    "auricle": "ext_auricle",
    "charisdb": "ext_charis",
    "scg_rhc_wearable": "ext_scg_rhc",
}


def _downsample_causal(arr_1hz: np.ndarray, step: int) -> np.ndarray:
    """Strictly causal non-overlapping bin mean from 1 Hz to `step`-second cadence."""
    if step == 1:
        return arr_1hz.astype(np.float32, copy=False)
    n_bins = len(arr_1hz) // step
    if n_bins == 0:
        return np.empty((0, arr_1hz.shape[1]), dtype=np.float32)
    reshaped = arr_1hz[: n_bins * step].reshape(n_bins, step, arr_1hz.shape[1])
    with np.errstate(all="ignore"):
        out = np.nanmean(reshaped, axis=1).astype(np.float32)
    # Preserve sparse NIBP channels using last finite value in bin rather than diluting
    for nibp_ci in (10, 11, 12):
        sub = reshaped[:, :, nibp_ci]
        fin = np.isfinite(sub)
        has = np.any(fin, axis=1)
        if np.any(has):
            # Take last finite value inside each causal bin
            idx = np.where(fin, np.arange(step)[None, :], -1).max(axis=1)
            rows = np.flatnonzero(has)
            out[rows, nibp_ci] = sub[rows, idx[rows]]
    return out


def _load_one_case_numeric(task: tuple[str, Path, Path]) -> dict[str, Any] | None:
    ds_name, meta_p, num_p = task
    try:
        meta = json.loads(meta_p.read_text())
        z = np.load(num_p)
        base = z["num_1hz"].astype(np.float32)  # [T, 13]
        T = len(base)
        if T < 120:
            return None
        # Strictly causal physiological cleaning (bounds + SBP>MAP>DBP + flush spikes + arterial flatlines)
        base, _ = clean_multivariate_vitals(base, BASE_NUMERIC_CHANNELS)

        full = np.full((T, len(PACKED_CHANNELS)), np.nan, dtype=np.float32)
        full[:, :13] = base
        for ci, k in [(13, "ABP_dpdt_max"), (14, "ABP_ppv"), (15, "PPG_amp")]:
            if k in z:
                v = z[k].astype(np.float32).reshape(-1)
                m = min(T, len(v))
                full[:m, ci] = v[:m]

        s10 = _downsample_causal(full, 10)
        s1m = _downsample_causal(full, 60)

        # Fingerprint at 1-min cadence (or 10s for shorter recordings) for zero-leakage dedup!
        fp_src = s1m if len(s1m) >= 60 else s10
        fps = waveform_fingerprints(
            fp_src[:, 0],
            fp_src[:, 3],
            window_steps=min(60, max(20, len(fp_src) // 2)),
            stride_steps=15,
        )

        # Keep 1-Hz series ONLY when recording has rich continuous invasive/CNAP MAP (>= 300s)
        valid_map_1hz = int(np.sum(np.isfinite(full[:, 0])))
        valid_nibp_1hz = int(np.sum(np.isfinite(full[:, 10])))
        valid_hr_1hz = int(np.sum(np.isfinite(full[:, 3])))
        if valid_map_1hz < 60 and valid_nibp_1hz < 5:
            return None

        # Keep up to 2h contiguous high-validity slice for 1-Hz store (keeps RAM & disk <5 GB
        # even at 200k+ ICU hours, while store_10s & store_1m retain 100% full stay duration!)
        s1hz_slice = None
        if valid_map_1hz >= 300:
            max_1hz_sec = 7200
            if T <= max_1hz_sec:
                s1hz_slice = full
            else:
                # Pick the 2-hour block with highest finite MAP density
                ok_m = np.isfinite(full[:, 0]).astype(np.int32)
                cs = np.concatenate([[0], np.cumsum(ok_m)])
                counts = cs[max_1hz_sec:] - cs[:-max_1hz_sec]
                best_s = int(np.argmax(counts))
                s1hz_slice = full[best_s : best_s + max_1hz_sec].copy()

        return {
            "dataset": ds_name,
            "case_id": str(meta["case_id"]),
            "record_key": f"{ds_name}/{meta['case_id']}",
            "subject_id": str(meta.get("subject_id", f"{ds_name}_{meta['case_id']}")),
            "license": str(meta.get("license", "unknown")),
            "bp_source": str(meta.get("bp_source", "invasive_abp" if valid_map_1hz >= 60 else "nibp_cuff")),
            "dur_s": T,
            "valid_map_s": valid_map_1hz,
            "valid_nibp_s": valid_nibp_1hz,
            "valid_hr_s": valid_hr_1hz,
            "saved_wav": bool(meta.get("saved_wav_125hz", False)),
            "s10": s10,
            "s1m": s1m,
            "s1hz": s1hz_slice,
            "fingerprints": fps,
        }
    except Exception:
        return None


def _pack_cadence_split(
    records: list[dict[str, Any]],
    key: str,
    out_dir: Path,
    split_name: str,
    min_len: int,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Pack variable-length records into contiguous `(series.npy, offsets.npy, meta.json)`."""
    kept = [r for r in records if r.get(key) is not None and len(r[key]) >= min_len]
    if max_records is not None and len(kept) > max_records:
        # Deterministic subsample stratified by subject order
        idx = np.linspace(0, len(kept) - 1, max_records, dtype=np.int64)
        kept = [kept[i] for i in idx]

    out_dir.mkdir(parents=True, exist_ok=True)
    if not kept:
        return {"split": split_name, "n_records": 0, "total_steps": 0}

    offsets = np.zeros(len(kept) + 1, dtype=np.int64)
    for i, r in enumerate(kept):
        offsets[i + 1] = offsets[i] + len(r[key])
    total_steps = int(offsets[-1])

    mat = np.empty((total_steps, len(PACKED_CHANNELS)), dtype=np.float32)
    rec_meta = []
    for i, r in enumerate(kept):
        a, b = int(offsets[i]), int(offsets[i + 1])
        mat[a:b] = r[key]
        rec_meta.append({
            "idx": i,
            "record_key": r["record_key"],
            "dataset": r["dataset"],
            "subject_id": r["subject_id"],
            "bp_source": r["bp_source"],
            "license": r["license"],
            "n_steps": b - a,
            "valid_map_steps": int(np.sum(np.isfinite(r[key][:, 0]))),
            "valid_nibp_steps": int(np.sum(np.isfinite(r[key][:, 10]))),
            "valid_hr_steps": int(np.sum(np.isfinite(r[key][:, 3]))),
        })

    np.save(out_dir / f"series_{split_name}.npy", mat)
    np.save(out_dir / f"offsets_{split_name}.npy", offsets)
    (out_dir / f"records_{split_name}.json").write_text(json.dumps(rec_meta, indent=1) + "\n")
    return {
        "split": split_name,
        "n_records": len(kept),
        "n_subjects": len({r["subject_id"] for r in kept}),
        "total_steps": total_steps,
        "bytes": int(mat.nbytes),
    }


def _extract_wav_chunks_one(task: tuple[dict[str, Any], Path, int, int, int]) -> dict[str, Any] | None:
    """Extract up to `max_chunks` clean 30-second 125 Hz chunks + 1 Hz [MAP,SBP,DBP,HR] from one case."""
    rec_info, stores_root, chunk_sec, stride_sec, max_chunks = task
    ds = rec_info["dataset"]
    cid = rec_info["case_id"]
    wav_p = stores_root / ds / "wav_125hz" / f"{cid}.npz"
    num_p = stores_root / ds / "num_1hz" / f"{cid}.npz"
    if not wav_p.exists() or not num_p.exists():
        return None
    try:
        q = np.load(wav_p)["wav_int16"]  # [4, T*125] int16: ECG_II, ECG_V5, PPG, ABP
        num = np.load(num_p)["num_1hz"].astype(np.float32)  # [T, 13]
        fs = 125
        n_sec = min(len(num), q.shape[1] // fs)
        if n_sec < chunk_sec:
            return None
        # Need at least ECG_II or PPG AND valid MAP/SBP/DBP targets!
        valid_ecg = (q[0] != INT16_MISSING)
        valid_ppg = (q[2] != INT16_MISSING)
        has_ecg_or_ppg = valid_ecg | valid_ppg
        if float(np.mean(has_ecg_or_ppg[: n_sec * fs])) < 0.05:
            return None

        starts = list(range(0, n_sec - chunk_sec + 1, stride_sec))
        if len(starts) > max_chunks * 3:
            pick = np.linspace(0, len(starts) - 1, max_chunks * 3, dtype=np.int64)
            starts = [starts[i] for i in pick]

        chunks_w = []
        chunks_y = []
        chunks_t = []
        chunks_mod = []  # bitmask: bit0=ECG_II, bit1=ECG_V5, bit2=PPG, bit3=ABP
        L_w = chunk_sec * fs
        for s in starts:
            if len(chunks_w) >= max_chunks:
                break
            a, b = s * fs, (s + chunk_sec) * fs
            w = q[:, a:b]
            # Check valid signal fraction on ECG or PPG
            e0 = float(np.mean(w[0] != INT16_MISSING))
            e1 = float(np.mean(w[1] != INT16_MISSING))
            p0 = float(np.mean(w[2] != INT16_MISSING))
            ab0 = float(np.mean(w[3] != INT16_MISSING))
            if max(e0, p0) < 0.80:
                continue
            y_seg = num[s : s + chunk_sec, :4].copy()  # [30, 4] = MAP, SBP, DBP, HR
            # Clean bounds
            map_ok = np.isfinite(y_seg[:, 0]) & (y_seg[:, 0] >= 25.0) & (y_seg[:, 0] <= 220.0)
            if float(np.mean(map_ok)) < 0.70:
                continue
            # Also require physiological SBP > MAP > DBP on finite samples
            y_seg[~map_ok, 0] = np.nan
            sbp_ok = np.isfinite(y_seg[:, 1]) & (y_seg[:, 1] > y_seg[:, 0] + 3.0) & (y_seg[:, 1] <= 300.0)
            dbp_ok = np.isfinite(y_seg[:, 2]) & (y_seg[:, 2] < y_seg[:, 0] - 3.0) & (y_seg[:, 2] >= 15.0)
            y_seg[~sbp_ok, 1] = np.nan
            y_seg[~dbp_ok, 2] = np.nan
            hr_ok = np.isfinite(y_seg[:, 3]) & (y_seg[:, 3] >= 25.0) & (y_seg[:, 3] <= 240.0)
            y_seg[~hr_ok, 3] = np.nan

            mod_mask = (1 if e0 >= 0.80 else 0) | (2 if e1 >= 0.80 else 0) | (4 if p0 >= 0.80 else 0) | (8 if ab0 >= 0.80 else 0)
            chunks_w.append(w)
            chunks_y.append(y_seg)
            chunks_t.append(s)
            chunks_mod.append(mod_mask)

        if not chunks_w:
            return None
        return {
            "record_key": rec_info["record_key"],
            "dataset": ds,
            "subject_id": rec_info["subject_id"],
            "bp_source": rec_info["bp_source"],
            "wav": np.stack(chunks_w, axis=0),             # [K, 4, 3750] int16
            "y_1hz": np.stack(chunks_y, axis=0),           # [K, 30, 4] float32
            "t_start_s": np.asarray(chunks_t, dtype=np.int32),
            "mod_mask": np.asarray(chunks_mod, dtype=np.uint8),
        }
    except Exception:
        return None


def _build_wav_split(
    records: list[dict[str, Any]],
    stores_root: Path,
    out_dir: Path,
    split_name: str,
    workers: int = 12,
    chunk_sec: int = 30,
    stride_sec: int = 60,
    max_chunks_per_case: int = 24,
) -> dict[str, Any]:
    wav_recs = [r for r in records if r.get("saved_wav")]
    out_dir.mkdir(parents=True, exist_ok=True)
    if not wav_recs:
        return {"split": split_name, "n_chunks": 0, "n_cases": 0}

    tasks = [(r, stores_root, chunk_sec, stride_sec, max_chunks_per_case) for r in wav_recs]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_wav_chunks_one, tasks, chunksize=8):
            if res is not None:
                results.append(res)

    if not results:
        return {"split": split_name, "n_chunks": 0, "n_cases": 0}

    n_tot = sum(len(r["t_start_s"]) for r in results)
    L_w = chunk_sec * 125
    wav_all = np.empty((n_tot, 4, L_w), dtype=np.int16)
    y_all = np.empty((n_tot, chunk_sec, 4), dtype=np.float32)
    t_all = np.empty(n_tot, dtype=np.int32)
    mod_all = np.empty(n_tot, dtype=np.uint8)
    case_idx_all = np.empty(n_tot, dtype=np.int32)
    # Historical same-case cuff anchor pointer (strictly causal: previous chunk >= 60s earlier in same case!)
    prev_anchor_idx = np.full(n_tot, -1, dtype=np.int32)
    prev_anchor_dt = np.full(n_tot, -1, dtype=np.int32)

    case_table = []
    cur = 0
    for ci, r in enumerate(results):
        k = len(r["t_start_s"])
        wav_all[cur : cur + k] = r["wav"]
        y_all[cur : cur + k] = r["y_1hz"]
        t_all[cur : cur + k] = r["t_start_s"]
        mod_all[cur : cur + k] = r["mod_mask"]
        case_idx_all[cur : cur + k] = ci
        # Link each chunk to a strictly earlier anchor chunk in the SAME recording (60s..1800s ago)
        ts = r["t_start_s"]
        for j in range(1, k):
            # Prefer anchor ~5-15 min earlier if available, else most recent >=60s earlier
            dts = ts[j] - ts[:j]
            ok = np.flatnonzero((dts >= 60) & (dts <= 3600))
            if len(ok) > 0:
                # Choose closest to 600s (10 min NIBP cuff cycle)
                best_local = int(ok[np.argmin(np.abs(dts[ok] - 600))])
                prev_anchor_idx[cur + j] = cur + best_local
                prev_anchor_dt[cur + j] = int(dts[best_local])
        case_table.append({
            "case_idx": ci,
            "record_key": r["record_key"],
            "dataset": r["dataset"],
            "subject_id": r["subject_id"],
            "bp_source": r["bp_source"],
            "start_chunk": cur,
            "n_chunks": k,
        })
        cur += k

    np.save(out_dir / f"wav_{split_name}.npy", wav_all)
    np.save(out_dir / f"y1hz_{split_name}.npy", y_all)
    np.savez_compressed(
        out_dir / f"index_{split_name}.npz",
        t_start_s=t_all,
        mod_mask=mod_all,
        case_idx=case_idx_all,
        prev_anchor_idx=prev_anchor_idx,
        prev_anchor_dt=prev_anchor_dt,
    )
    (out_dir / f"cases_{split_name}.json").write_text(json.dumps(case_table, indent=1) + "\n")
    n_anchored = int(np.sum(prev_anchor_idx >= 0))
    return {
        "split": split_name,
        "n_cases": len(results),
        "n_subjects": len({r["subject_id"] for r in results}),
        "n_chunks": n_tot,
        "n_cuff_anchored": n_anchored,
        "wav_gb": round(wav_all.nbytes / 1e9, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-wav-chunks-per-case", type=int, default=20)
    ap.add_argument("--skip-wav", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_root.mkdir(parents=True, exist_ok=True)

    # 1. Discover all extracted per-case metadata across stores/
    tasks: list[tuple[str, Path, Path]] = []
    ds_discovered: dict[str, int] = {}
    for ds_dir in sorted(args.stores_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        meta_dir = ds_dir / "meta"
        num_dir = ds_dir / "num_1hz"
        if not meta_dir.is_dir() or not num_dir.is_dir():
            continue
        ds_name = ds_dir.name
        metas = sorted(meta_dir.glob("*.json"))
        cnt = 0
        for mp in metas:
            np_file = num_dir / f"{mp.stem}.npz"
            if np_file.exists():
                tasks.append((ds_name, mp, np_file))
                cnt += 1
        if cnt:
            ds_discovered[ds_name] = cnt

    print(f"[build_unified] Discovered {len(tasks)} extracted cases across {ds_discovered}", flush=True)

    # 2. Load & causally clean numerics + compute zero-leakage fingerprints in parallel
    records: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, res in enumerate(ex.map(_load_one_case_numeric, tasks, chunksize=16), 1):
            if res is not None:
                records.append(res)
            if idx % 1000 == 0 or idx == len(tasks):
                print(f"  loaded {idx}/{len(tasks)} -> kept {len(records)} valid ({time.monotonic() - t0:.1f}s)", flush=True)

    # 3. Assign strict patient-level splits (internal vs zero-shot external hospitals!)
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_ds.setdefault(r["dataset"], []).append(r)

    for ds_name, ds_recs in sorted(by_ds.items()):
        if ds_name in EXTERNAL_ZEROSHOT_DATASETS:
            ext_key = EXTERNAL_ZEROSHOT_DATASETS[ds_name]
            split_records.setdefault(ext_key, []).extend(ds_recs)
        elif ds_name in INTERNAL_MULTISPLIT_DATASETS:
            sub_map = assign_patient_splits(
                [r["subject_id"] for r in ds_recs],
                train_frac=0.72,
                val_frac=0.14,
                test_frac=0.14,
                seed=args.seed,
            )
            for r in ds_recs:
                sp = sub_map[r["subject_id"]]
                split_records[sp].append(r)
        else:
            # Any new extra dataset defaults to patient-stratified internal split
            sub_map = assign_patient_splits(
                [r["subject_id"] for r in ds_recs],
                train_frac=0.72,
                val_frac=0.14,
                test_frac=0.14,
                seed=args.seed,
            )
            for r in ds_recs:
                split_records[sub_map[r["subject_id"]]].append(r)

    # 4. Automated Cross-Split Waveform-Fingerprint Zero-Leakage Audit!
    protected_fps: set[str] = set()
    for sp_name, sp_list in split_records.items():
        if sp_name != "train":
            for r in sp_list:
                protected_fps.update(r["fingerprints"])

    train_fp_map = {r["record_key"]: r["fingerprints"] for r in split_records["train"]}
    overlaps = detect_fingerprint_overlaps(train_fp_map, protected_fps)
    quarantined = sorted(overlaps.keys())
    if quarantined:
        qset = set(quarantined)
        split_records["train"] = [r for r in split_records["train"] if r["record_key"] not in qset]
        print(f"[build_unified] QUARANTINED {len(quarantined)} train records overlapping val/test/ext fingerprints!", flush=True)

    # Also verify 0 subject_id intersections across train / val / test!
    s_tr = {r["subject_id"] for r in split_records["train"]}
    s_va = {r["subject_id"] for r in split_records["val"]}
    s_te = {r["subject_id"] for r in split_records["test"]}
    assert len(s_tr & s_va) == 0, f"Subject overlap train/val: {len(s_tr & s_va)}"
    assert len(s_tr & s_te) == 0, f"Subject overlap train/test: {len(s_tr & s_te)}"
    assert len(s_va & s_te) == 0, f"Subject overlap val/test: {len(s_va & s_te)}"

    # Re-verify 0 fingerprint overlap after quarantine
    post_overlaps = detect_fingerprint_overlaps(
        {r["record_key"]: r["fingerprints"] for r in split_records["train"]},
        protected_fps,
    )
    assert len(post_overlaps) == 0, f"Residual fingerprint overlap: {len(post_overlaps)}"

    leakage_audit = {
        "n_protected_fingerprints": len(protected_fps),
        "quarantined_train_records": quarantined,
        "post_quarantine_overlaps": len(post_overlaps),
        "subject_overlaps": {"train_val": 0, "train_test": 0, "val_test": 0},
        "zero_leakage_verified": True,
    }
    (args.out_root / "leakage_audit.json").write_text(json.dumps(leakage_audit, indent=2) + "\n")
    print(f"[build_unified] ZERO-LEAKAGE AUDIT PASSED: {json.dumps(leakage_audit)}", flush=True)

    # 5. Pack multi-cadence numeric stores: store_10s, store_1m, store_1hz
    pack_summary: dict[str, Any] = {"store_10s": {}, "store_1m": {}, "store_1hz": {}, "wav_125hz": {}}
    for sp_name, sp_list in sorted(split_records.items()):
        pack_summary["store_10s"][sp_name] = _pack_cadence_split(
            sp_list, "s10", args.out_root / "store_10s", sp_name, min_len=90
        )
        pack_summary["store_1m"][sp_name] = _pack_cadence_split(
            sp_list, "s1m", args.out_root / "store_1m", sp_name, min_len=45
        )
        pack_summary["store_1hz"][sp_name] = _pack_cadence_split(
            sp_list, "s1hz", args.out_root / "store_1hz", sp_name, min_len=360
        )
        print(
            f"  [packed {sp_name:14s}] 10s={pack_summary['store_10s'][sp_name]['n_records']} recs | "
            f"1m={pack_summary['store_1m'][sp_name]['n_records']} recs | "
            f"1hz={pack_summary['store_1hz'][sp_name]['n_records']} recs",
            flush=True,
        )

    # 6. Pack mmap-ready 125 Hz synchronized waveform chunks for Tier-1 swinus-jepa & Mode 2 Cuff-Anchored BP
    if not args.skip_wav:
        for sp_name, sp_list in sorted(split_records.items()):
            ws = _build_wav_split(
                sp_list,
                args.stores_root,
                args.out_root / "wav_125hz",
                sp_name,
                workers=args.workers,
                chunk_sec=30,
                stride_sec=60,
                max_chunks_per_case=args.max_wav_chunks_per_case,
            )
            pack_summary["wav_125hz"][sp_name] = ws
            print(f"  [wav_125hz {sp_name:14s}] {json.dumps(ws)}", flush=True)

    # 7. Write locked splits_manifest.json (`test_locked=True`!)
    manifest = {
        "schema_version": "swinus_unified_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_locked": True,
        "seed": args.seed,
        "packed_channels": list(PACKED_CHANNELS),
        "datasets_discovered": ds_discovered,
        "split_counts": {k: len(v) for k, v in split_records.items()},
        "dataset_breakdown_by_split": {
            sp: {ds: sum(1 for r in lst if r["dataset"] == ds) for ds in sorted({r["dataset"] for r in lst})}
            for sp, lst in split_records.items()
        },
        "leakage_audit": leakage_audit,
        "pack_summary": pack_summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (args.out_root / "splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[build_unified] COMPLETE in {time.monotonic() - t0:.1f}s -> {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
