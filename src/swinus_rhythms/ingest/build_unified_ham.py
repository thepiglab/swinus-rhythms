"""Build `unified_v3_ham` — Zero-Leakage 24-Channel Multimodal (Hemodynamic + Causal ECG) &
Synchronized 125 Hz Waveform + Clinical Covariate Store for `Swinus Rhythms (HAM)`.

Preserves 100% EXACT `unified_v2` patient split assignments (`assign_patient_splits`, seed=2026),
runs full dual-fingerprint leakage verification, keeps `test_locked=True`, and outputs:
  1. `store_10s/` & `store_1m/`: 24 packed channels `[T, 24]`
       0..15: MAP, SBP, DBP, HR, SpO2, PR, RESP, EtCO2, Temp, CVP, NIBP_MAP, NIBP_SBP, NIBP_DBP, ABP_dpdt_max, ABP_ppv, PPG_amp
      16..23: ECG_HR, ECG_RMSSD, ECG_SDNN, ECG_RR_IRREG, ECG_R_AMP, ECG_QRS_MS, ECG_ST_MV, ECG_PPG_PTT_MS
  2. `wav_125hz_ham/`: Synchronized 30-second 125 Hz chunks (`[N, 4, 3750]` int16 = `[ECG_II, ECG_V5, PPG, ABP]`)
     + aligned 1 Hz clinical covariates (`[N, 30, 10]` float16 = `[MAP, SBP, DBP, HR, SpO2, RESP, EtCO2, Temp, NIBP_MAP, CVP]`)
     for joint Any-Subset 125 Hz waveform forecasting (`swinus-ham-wav`)!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from swinus_rhythms.ingest.build_unified_store import (
    EXTERNAL_ZEROSHOT_DATASETS,
    INTERNAL_MULTISPLIT_DATASETS,
    PACKED_CHANNELS,
    _downsample_causal,
)
from swinus_rhythms.ingest.extract_ecg_tracks import ECG_1HZ_CHANNELS
from swinus_rhythms.schema import BASE_NUMERIC_CHANNELS, INT16_MISSING, clean_multivariate_vitals
from swinus_rhythms.splits import (
    assert_disjoint_records,
    assign_patient_splits,
    detect_fingerprint_overlaps,
    waveform_fingerprints,
)

HAM_24_CHANNELS: tuple[str, ...] = (*PACKED_CHANNELS, *ECG_1HZ_CHANNELS)
# 10 aligned 1 Hz clinical channels stored alongside each 30s 125 Hz waveform chunk:
WAV_COV_CHANNELS: tuple[str, ...] = ("MAP", "SBP", "DBP", "HR", "SpO2", "RESP", "EtCO2", "Temp", "NIBP_MAP", "CVP")
WAV_COV_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 10, 9)

# Additional ECG+RESP/Ischemia datasets (can train/val on ECG even when ABP is absent!)
HAM_EXTRA_MULTISPLIT = frozenset({"fantasia", "edb"})


def _load_one_case_ham(task: tuple[str, Path, Path, Path, Path]) -> dict[str, Any] | None:
    ds_name, meta_p, num_p, ecg_p, wav_p = task
    try:
        meta = json.loads(meta_p.read_text())
        z = np.load(num_p)
        base = z["num_1hz"].astype(np.float32)  # [T, 13]
        T = len(base)
        if T < 60:
            return None
        base, _ = clean_multivariate_vitals(base, BASE_NUMERIC_CHANNELS)

        full = np.full((T, len(HAM_24_CHANNELS)), np.nan, dtype=np.float32)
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

        # Must have EITHER >=60 valid MAP/NIBP seconds OR >=60 valid ECG_HR seconds!
        valid_map = int(np.sum(np.isfinite(full[:, 0])))
        valid_nibp = int(np.sum(np.isfinite(full[:, 10])))
        valid_ecg_hr = int(np.sum(np.isfinite(full[:, 16])))
        if max(valid_map, valid_nibp, valid_ecg_hr) < 60:
            return None

        arr_10s = _downsample_causal(full, 10)
        arr_1m = _downsample_causal(full, 60)
        # Waveform fingerprint strictly on 1-min MAP/HR (exact same scheme as unified_v2!)
        fps = waveform_fingerprints(arr_1m[:, 0], arr_1m[:, 3], window_steps=60, stride_steps=30) if len(arr_1m) >= 60 else set()

        return {
            "record_key": f"{ds_name}/{meta_p.stem}",
            "dataset": ds_name,
            "subject_id": str(meta.get("subject_id", f"{ds_name}_{meta_p.stem}")),
            "bp_source": str(meta.get("bp_source", "unknown")),
            "license": str(meta.get("license", "unknown")),
            "dur_s": T,
            "valid_map_s": valid_map,
            "valid_nibp_s": valid_nibp,
            "valid_ecg_hr_s": valid_ecg_hr,
            "fps": fps,
            "arr_10s": arr_10s,
            "arr_1m": arr_1m,
            "wav_path": str(wav_p) if wav_p.exists() else "",
            "num_1hz_cov10": full[:, list(WAV_COV_IDX)].astype(np.float16),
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
            })
        series = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        np.save(out_dir / f"series_{split}.npy", series)
        np.save(out_dir / f"offsets_{split}.npy", np.asarray(offsets, dtype=np.int64))
        (out_dir / f"records_{split}.json").write_text(json.dumps(records, indent=2) + "\n")
        summary[split] = {"n_records": len(records), "n_steps": int(len(series)), "n_channels": int(series.shape[1])}
    return summary


def _pack_wav_ham_chunks(
    cases_by_split: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    chunk_s: int = 30,
    max_chunks_per_case: int = 20,
    fs: int = 125,
) -> dict[str, Any]:
    """Pack synchronized 30s 125 Hz `[4, 3750]` waveforms + aligned 1 Hz `[30, 10]` clinical covariates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    chunk_n = chunk_s * fs
    for split in ("train", "val", "test", "ext_mghdb", "ext_auricle", "ext_mimic4", "ext_charis"):
        items = cases_by_split.get(split, [])
        if not items:
            continue
        wav_list: list[np.ndarray] = []
        cov_list: list[np.ndarray] = []
        pid_list: list[int] = []
        ds_list: list[str] = []
        rkey_list: list[str] = []
        mod_mask_list: list[np.ndarray] = []
        subj_to_id: dict[str, int] = {}

        for it in items:
            wp_str = it.get("wav_path", "")
            if not wp_str:
                continue
            try:
                q = np.load(wp_str)["wav_int16"]  # [4, N]
            except Exception:
                continue
            if q.ndim != 2 or q.shape[0] < 4 or q.shape[1] < chunk_n:
                continue
            cov10 = it["num_1hz_cov10"]  # [T, 10]
            max_s = min(q.shape[1] // fs, len(cov10))
            n_avail = (max_s - chunk_s) // chunk_s + 1
            if n_avail <= 0:
                continue
            stride_s = max(chunk_s, ((max_s - chunk_s) // max(1, max_chunks_per_case)))
            starts = list(range(0, max_s - chunk_s + 1, stride_s))[:max_chunks_per_case]

            sid = it["subject_id"]
            if sid not in subj_to_id:
                subj_to_id[sid] = len(subj_to_id)
            pid = subj_to_id[sid]

            for s0 in starts:
                seg = q[:, s0 * fs : (s0 + chunk_s) * fs]
                if seg.shape[1] != chunk_n:
                    continue
                # Require at least one valid cardiac waveform (ECG or ABP or PPG) >= 75% finite!
                valid_ch = np.array([float(np.mean(seg[c] != INT16_MISSING)) >= 0.75 for c in range(4)], dtype=np.uint8)
                # Prefer chunks with >=2 modalities OR clean ECG/ABP
                if valid_ch.sum() == 0:
                    continue
                # Reject flatline chunks
                alive = False
                for c in range(4):
                    if valid_ch[c]:
                        vals = seg[c][seg[c] != INT16_MISSING]
                        if len(vals) > 50 and int(np.max(vals)) - int(np.min(vals)) > 10:
                            alive = True
                            break
                if not alive:
                    continue
                wav_list.append(seg.astype(np.int16, copy=True))
                cov_list.append(cov10[s0 : s0 + chunk_s].astype(np.float16, copy=True))
                pid_list.append(pid)
                ds_list.append(it["dataset"])
                rkey_list.append(it["record_key"])
                mod_mask_list.append(valid_ch)

        if not wav_list:
            continue
        wav_arr = np.stack(wav_list, axis=0)      # [N, 4, 3750] int16
        cov_arr = np.stack(cov_list, axis=0)      # [N, 30, 10] float16
        mod_arr = np.stack(mod_mask_list, axis=0) # [N, 4] uint8
        np.save(out_dir / f"wav_{split}.npy", wav_arr)
        np.save(out_dir / f"cov_{split}.npy", cov_arr)
        np.save(out_dir / f"mod_mask_{split}.npy", mod_arr)
        np.save(out_dir / f"pid_{split}.npy", np.asarray(pid_list, dtype=np.int32))
        (out_dir / f"meta_{split}.json").write_text(json.dumps({
            "split": split,
            "n_chunks": int(len(wav_list)),
            "n_subjects": int(len(subj_to_id)),
            "n_ecg_abp_paired": int(np.sum((mod_arr[:, 0] | mod_arr[:, 1]) & mod_arr[:, 3])),
            "n_ecg_ppg_abp_triple": int(np.sum((mod_arr[:, 0] | mod_arr[:, 1]) & mod_arr[:, 2] & mod_arr[:, 3])),
            "wav_channels": ["ECG_II", "ECG_V5", "PPG", "ABP"],
            "cov_channels": list(WAV_COV_CHANNELS),
            "datasets": {d: ds_list.count(d) for d in sorted(set(ds_list))},
            "record_keys": rkey_list,
        }, indent=2) + "\n")
        summary[split] = {
            "n_chunks": int(len(wav_list)),
            "n_subjects": int(len(subj_to_id)),
            "n_ecg_abp_paired": int(np.sum((mod_arr[:, 0] | mod_arr[:, 1]) & mod_arr[:, 3])),
            "n_triple": int(np.sum((mod_arr[:, 0] | mod_arr[:, 1]) & mod_arr[:, 2] & mod_arr[:, 3])),
        }
        print(f"  [wav_125hz_ham] split={split}: {summary[split]}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-wav-chunks-per-case", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    allowed_internal = INTERNAL_MULTISPLIT_DATASETS | HAM_EXTRA_MULTISPLIT

    tasks: list[tuple[str, Path, Path, Path, Path]] = []
    for ds_dir in sorted(args.stores_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        if ds not in allowed_internal and ds not in EXTERNAL_ZEROSHOT_DATASETS:
            continue
        mdir, ndir, edir, wdir = ds_dir / "meta", ds_dir / "num_1hz", ds_dir / "ecg_1hz", ds_dir / "wav_125hz"
        if not mdir.is_dir() or not ndir.is_dir():
            continue
        for mp in sorted(mdir.glob("*.json")):
            np_f = ndir / f"{mp.stem}.npz"
            if np_f.exists():
                tasks.append((ds, mp, np_f, edir / f"{mp.stem}.npz", wdir / f"{mp.stem}.npz"))

    print(f"[build_unified_ham] Loading {len(tasks)} cases across stores (workers={args.workers})...", flush=True)
    loaded: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_load_one_case_ham, tasks, chunksize=16), 1):
            if res is not None:
                loaded.append(res)
            if i % 2000 == 0 or i == len(tasks):
                print(f"  loaded {len(loaded)}/{i} valid cases ({time.monotonic() - t0:.1f}s)", flush=True)

    # Order-independent patient split assignment (EXACTLY preserves unified_v2 patient splits!)
    internal_subjs = sorted({it["subject_id"] for it in loaded if it["dataset"] in allowed_internal})
    subj_split = assign_patient_splits(internal_subjs, seed=args.seed)

    cases_by_split: dict[str, list[dict[str, Any]]] = {}
    for it in loaded:
        ds = it["dataset"]
        sp = EXTERNAL_ZEROSHOT_DATASETS[ds] if ds in EXTERNAL_ZEROSHOT_DATASETS else subj_split[it["subject_id"]]
        cases_by_split.setdefault(sp, []).append(it)

    # Hard patient-disjointness assertion across train/val/test BEFORE packing!
    assert_disjoint_records(
        [it["subject_id"] for it in cases_by_split.get("train", [])],
        [it["subject_id"] for it in cases_by_split.get("val", [])],
        [it["subject_id"] for it in cases_by_split.get("test", [])],
    )

    # Zero-leakage dual-fingerprint audit: quarantine any train record matching val/test/ext_* AND audit val vs test/ext_*!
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
        for tr_k in ov:
            quarantine.add(tr_k)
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
        for vk in ov_v:
            quarantine_val.add(vk)
    if quarantine:
        cases_by_split["train"] = [it for it in cases_by_split.get("train", []) if it["record_key"] not in quarantine]
    if quarantine_val:
        cases_by_split["val"] = [it for it in cases_by_split.get("val", []) if it["record_key"] not in quarantine_val]
    print(f"[build_unified_ham] Leakage audit: {leak_audit} (quarantined={len(quarantine)})", flush=True)

    pack_10s = _pack_numeric_cadence(cases_by_split, "arr_10s", args.out_dir / "store_10s")
    pack_1m = _pack_numeric_cadence(cases_by_split, "arr_1m", args.out_dir / "store_1m")
    pack_wav = _pack_wav_ham_chunks(cases_by_split, args.out_dir / "wav_125hz_ham", max_chunks_per_case=args.max_wav_chunks_per_case)

    manifest = {
        "schema_version": "unified_v3_ham",
        "test_locked": True,
        "seed": args.seed,
        "channels_24": list(HAM_24_CHANNELS),
        "wav_cov_channels": list(WAV_COV_CHANNELS),
        "split_counts": {sp: len(v) for sp, v in sorted(cases_by_split.items())},
        "leakage_audit": leak_audit,
        "quarantined_train": sorted(quarantine),
        "pack_10s": pack_10s,
        "pack_1m": pack_1m,
        "pack_wav_125hz_ham": pack_wav,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[build_unified_ham] DONE in {time.monotonic() - t0:.1f}s! split_counts={manifest['split_counts']}", flush=True)


if __name__ == "__main__":
    main()
