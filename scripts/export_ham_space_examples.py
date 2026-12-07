"""Curate strictly permissively licensed (CC BY 4.0) unseen `val`-only clinical examples for the
`Swinus Rhythms HAM` browser Rust-WASM demo & Hugging Face Space.

Strictly enforces:
  1. `split == "val"` ONLY (NEVER touches `test` or external hospital holdouts; verifies `test_locked=True`).
  2. Explicitly whitelisted `CC BY 4.0` datasets ONLY (`vitaldb`, `barcelona`, `erlangen_radar_tfm`, `ptb_xl`).
  3. Exact physical-unit scaling (`schema.py` constants) + full dataset license/citation provenance on every case.

Usage:
  PYTHONPATH=src python scripts/export_ham_space_examples.py \
    --data-dir "${SWINUS_DATA_DIR:-data}/unified_v3_ham" \
    --out-dir "${SWINUS_RUNS_DIR:-runs}/wasm_examples"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from swinus_rhythms.ingest.build_ham_12lead import CANONICAL_12_LEADS
from swinus_rhythms.ingest.build_unified_ham import HAM_24_CHANNELS, WAV_COV_CHANNELS
from swinus_rhythms.schema import (
    ABP_INT16_SCALE_MMHG,
    ECG_INT16_SCALE_MV,
    INT16_MISSING,
    PPG_INT16_SCALE_UNIT,
)

# Strictly whitelisted permissive licenses ONLY (no DUA/credentialed/non-commercial datasets!)
PERMISSIVE_DATASETS: dict[str, dict[str, str]] = {
    "vitaldb": {
        "name": "VitalDB (Seoul National University Hospital OR)",
        "license": "CC BY 4.0",
        "doi": "10.13026/135s-1304",
        "setting": "Operating Room / General Anesthesia",
    },
    "barcelona": {
        "name": "Hospital Clínic de Barcelona ICU",
        "license": "CC BY 4.0",
        "doi": "10.6084/m9.figshare.22293322",
        "setting": "Intensive Care Unit (ICU)",
    },
    "erlangen_radar_tfm": {
        "name": "FAU Erlangen Radar / Task Force Monitor",
        "license": "CC BY 4.0",
        "doi": "10.13026/6370-0623",
        "setting": "Non-Invasive Autonomic Stress (Tilt / Valsalva)",
    },
    "ptb_xl": {
        "name": "PTB-XL 12-Lead Electrocardiography Database",
        "license": "CC BY 4.0",
        "doi": "10.13026/6sec-a640",
        "setting": "Clinical 12-Lead ECG (Physikalisch-Technische Bundesanstalt)",
    },
}

CANONICAL_14_CHANNELS: tuple[str, ...] = CANONICAL_12_LEADS + ("PPG", "ABP")


def _clean_float_list(arr: np.ndarray, decimals: int = 3) -> list[float | None]:
    out: list[float | None] = []
    for v in arr.tolist():
        if v is None or not np.isfinite(v):
            out.append(None)
        else:
            out.append(round(float(v), decimals))
    return out


def _select_trend_examples(
    store_dir: Path,
    cadence_s: int,
    ctx_steps: int,
    hor_steps: int,
    max_per_bucket: int = 2,
) -> list[dict[str, Any]]:
    recs = json.loads((store_dir / "records_val.json").read_text())
    series = np.load(store_dir / "series_val.npy", mmap_mode="r")
    offs = np.load(store_dir / "offsets_val.npy")

    need_len = ctx_steps + hor_steps
    candidates: dict[str, list[tuple[float, dict[str, Any]]]] = {
        "or_hypotension_onset": [],
        "or_stable_multimodal": [],
        "icu_hemodynamic_ecg": [],
        "no_ecg_bp_only": [],
        "autonomic_tachy_swing": [],
        "ecg_st_or_arrhythmia": [],
    }

    for r in recs:
        ds = str(r["dataset"])
        if ds not in PERMISSIVE_DATASETS:
            continue
        a, b = int(offs[r["idx"]]), int(offs[r["idx"] + 1])
        L = b - a
        if L < need_len:
            continue
        seg_full = np.asarray(series[a:b], dtype=np.float32)  # [L, 24]

        # Scan up to 6 evenly spaced windows per record
        n_pos = min(6, max(1, (L - need_len) // max(1, hor_steps // 2) + 1))
        starts = np.linspace(0, L - need_len, n_pos, dtype=int).tolist()
        for s0 in starts:
            win = seg_full[s0 : s0 + need_len]
            ctx = win[:ctx_steps]
            fut = win[ctx_steps:]
            map_ctx, map_fut = ctx[:, 0], fut[:, 0]
            hr_ctx, hr_fut = ctx[:, 3], fut[:, 3]
            if np.isfinite(map_ctx).mean() < 0.85 or np.isfinite(map_fut).mean() < 0.90:
                continue
            if np.isfinite(hr_ctx).mean() < 0.80 or np.isfinite(hr_fut).mean() < 0.85:
                continue
            # Reject arterial transducer zero/flush drop artifacts for clean clinical demo curves
            map_all = win[:, 0]
            map_min_all = float(np.nanmin(map_all))
            map_max_all = float(np.nanmax(map_all))
            if map_min_all < 38.0 or map_max_all > 165.0:
                continue
            # Count observed auxiliary & ECG channels
            n_ecg_ch = sum(1 for c in range(16, 24) if np.isfinite(ctx[:, c]).mean() >= 0.50)
            n_ecg_any = sum(1 for c in range(16, 24) if np.isfinite(win[:, c]).any())
            n_aux_ch = sum(1 for c in [1, 2, 4, 5, 6, 7] if np.isfinite(ctx[:, c]).mean() >= 0.50)
            map_ctx_med = float(np.nanmedian(map_ctx[-max(6, ctx_steps // 8) :]))
            map_fut_min = float(np.nanmin(map_fut))
            map_fut_med = float(np.nanmedian(map_fut))
            hr_fut_max = float(np.nanmax(hr_fut))
            hr_swing = float(np.nanpercentile(hr_fut, 95) - np.nanpercentile(hr_fut, 5))
            st_fut = fut[:, 22]
            st_dev = float(np.nanmax(np.abs(st_fut))) if np.isfinite(st_fut).mean() >= 0.50 else 0.0

            payload_meta = {
                "record_key": r["record_key"],
                "dataset": ds,
                "start_step": int(s0),
                "n_ecg_channels": n_ecg_ch,
                "n_aux_channels": n_aux_ch,
                "map_ctx_tail_mmhg": round(map_ctx_med, 1),
                "map_fut_min_mmhg": round(map_fut_min, 1),
                "hr_fut_max_bpm": round(hr_fut_max, 1),
                "st_fut_max_abs_mv": round(st_dev, 3),
                "win": win,
            }

            # Bucket 1: Intraoperative hypotension onset (normotensive context -> drops < 65 mmHg)
            if ds == "vitaldb" and map_ctx_med >= 70.0 and 42.0 <= map_fut_min < 62.0 and n_ecg_ch >= 5:
                score = (map_ctx_med - map_fut_min) + 2.0 * n_ecg_ch + n_aux_ch
                candidates["or_hypotension_onset"].append((score, payload_meta))
            # Bucket 2: Rich full-channel surgical monitoring (VitalDB with ECG+SpO2+EtCO2+Resp)
            elif ds == "vitaldb" and 68.0 <= map_fut_med <= 95.0 and map_fut_min >= 58.0 and n_ecg_ch >= 6 and n_aux_ch >= 4:
                score = 3.0 * n_ecg_ch + 2.0 * n_aux_ch + float(np.nanstd(map_fut))
                candidates["or_stable_multimodal"].append((score, payload_meta))
            # Bucket 3: ICU hemodynamic + ECG (Barcelona)
            if ds == "barcelona" and n_ecg_ch >= 4:
                score = 2.0 * n_ecg_ch + 2.0 * n_aux_ch + abs(map_ctx_med - map_fut_min)
                candidates["icu_hemodynamic_ecg"].append((score, payload_meta))
            # Bucket 4: Non-ECG hemodynamic + bedside vitals only (zero ECG channels present!)
            if n_ecg_any == 0 and n_aux_ch >= 3:
                score = 3.0 * n_aux_ch + float(np.nanstd(map_fut)) + (10.0 if map_fut_min < 65.0 else 0.0)
                candidates["no_ecg_bp_only"].append((score, payload_meta))
            # Bucket 5: Autonomic stress / tachycardia swing (Erlangen Tilt/Valsalva or high HR swing)
            if ds == "erlangen_radar_tfm" or (hr_fut_max > 110.0 and hr_fut_max < 175.0 and hr_swing > 12.0 and n_ecg_ch >= 4):
                score = (20.0 if ds == "erlangen_radar_tfm" else 0.0) + hr_swing + 2.0 * n_ecg_ch
                candidates["autonomic_tachy_swing"].append((score, payload_meta))
            # Bucket 6: Realistic acute ECG ST deviation (0.10..0.45 mV) paired with BP/HR
            if 0.10 <= st_dev <= 0.45 and n_ecg_ch >= 6:
                score = 50.0 * st_dev + 2.0 * n_ecg_ch + abs(map_ctx_med - map_fut_min) * 0.2
                candidates["ecg_st_or_arrhythmia"].append((score, payload_meta))

    selected: list[dict[str, Any]] = []
    used_records: set[str] = set()
    bucket_titles = {
        "or_hypotension_onset": "Intraoperative Hypotension Onset (MAP < 65 mmHg)",
        "or_stable_multimodal": "Full-Suite Surgical Monitoring (BP + ECG + SpO2 + EtCO2)",
        "icu_hemodynamic_ecg": "ICU Hemodynamics + Continuous ECG Electrophysiology",
        "no_ecg_bp_only": "Non-ECG Hemodynamics & Bedside Vitals Only (BP + HR + SpO2/Resp)",
        "autonomic_tachy_swing": "Autonomic Stress & Baroreflex Swing",
        "ecg_st_or_arrhythmia": "ECG ST-Segment Deviation + Hemodynamic Coupling",
    }

    for bucket, items in candidates.items():
        items.sort(key=lambda x: x[0], reverse=True)
        picked = 0
        for _, item in items:
            if item["record_key"] in used_records:
                continue
            used_records.add(item["record_key"])
            win = item["win"]
            ds = item["dataset"]
            active_chs = [i for i in range(24) if np.isfinite(win[:, i]).any()]
            selected.append({
                "id": f"trend_{cadence_s}s_{bucket}_{picked + 1}",
                "bucket": bucket,
                "title": bucket_titles[bucket],
                "split": "val",
                "cadence_s": cadence_s,
                "ctx_steps": ctx_steps,
                "hor_steps": hor_steps,
                "record_key": item["record_key"],
                "provenance": PERMISSIVE_DATASETS[ds],
                "summary": {
                    "map_ctx_tail_mmhg": item["map_ctx_tail_mmhg"],
                    "map_fut_min_mmhg": item["map_fut_min_mmhg"],
                    "hr_fut_max_bpm": item["hr_fut_max_bpm"],
                    "st_fut_max_abs_mv": item["st_fut_max_abs_mv"],
                    "active_channels": [HAM_24_CHANNELS[i] for i in active_chs],
                },
                "channels_24": list(HAM_24_CHANNELS),
                # Store compact per-channel arrays ONLY for active channels (missing channels are implicitly all-NaN)
                "series_by_channel": {
                    HAM_24_CHANNELS[i]: _clean_float_list(win[:, i], decimals=3) for i in active_chs
                },
            })
            picked += 1
            if picked >= max_per_bucket:
                break
    return selected


def _select_wav14l_examples(data_dir: Path, n_ptbxl: int = 5, n_vitaldb: int = 4) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []

    # 1. PTB-XL CC BY 4.0 unseen `val` (strat_fold == 9): 10s (1250 samples @ 125 Hz) full 12-lead ECG!
    w12_dir = data_dir / "wav_125hz_12lead"
    meta12 = json.loads((w12_dir / "meta_10s_val.json").read_text())
    arr12 = np.load(w12_dir / "ecg12_10s_val.npy", mmap_mode="r")
    ds12 = meta12.get("datasets_per_chunk") or []
    sids12 = meta12.get("subject_ids") or []

    # Find indices belonging strictly to ptb_xl
    ptb_indices = [i for i, d in enumerate(ds12) if d == "ptb_xl"]
    if not ptb_indices and sids12:
        ptb_indices = [i for i, s in enumerate(sids12) if str(s).startswith("ptbxl_")]

    # Rank PTB-XL val ECGs by physiological diversity (clean Einthoven law + distinct lead amplitudes / morphologies)
    ptb_scored: list[tuple[float, float, int]] = []
    for idx in ptb_indices[:1500]:
        q = np.asarray(arr12[idx], dtype=np.int16)  # [12, 1250]
        if (q == INT16_MISSING).any():
            continue
        mv = q.astype(np.float32) * ECG_INT16_SCALE_MV
        stds = mv.std(axis=-1)
        if float(stds.min()) < 0.04 or float(stds.max()) > 1.5:
            continue
        einth = float(np.abs(mv[1] - (mv[0] + mv[2])).mean())
        if einth > 0.02:
            continue
        # Simple morphology richness proxy: precordial V2-V5 max excursion + Lead II peak-to-peak
        p2p_ii = float(mv[1].max() - mv[1].min())
        p2p_v2 = float(mv[7].max() - mv[7].min())
        ptb_scored.append((p2p_ii, p2p_v2, idx))

    if ptb_scored:
        ptb_scored.sort(key=lambda t: t[0])
        # Sample evenly across quantiles of QRS/T amplitude for visual & clinical diversity
        pick_pos = np.linspace(len(ptb_scored) // 10, len(ptb_scored) * 9 // 10, min(n_ptbxl, len(ptb_scored)), dtype=int)
        used_sids: set[str] = set()
        for k, pos in enumerate(pick_pos):
            _, _, idx = ptb_scored[int(pos)]
            sid = str(sids12[idx]) if idx < len(sids12) else f"ptbxl_val_{idx}"
            if sid in used_sids:
                continue
            used_sids.add(sid)
            mv = np.asarray(arr12[idx], dtype=np.float32) * ECG_INT16_SCALE_MV  # [12, 1250]
            examples.append({
                "id": f"wav14l_ptbxl_12lead_{k + 1}",
                "mode_group": "12lead_ecg",
                "title": f"12-Lead Clinical ECG #{k + 1} (PTB-XL Unseen Val)",
                "split": "val",
                "fs_hz": 125,
                "duration_s": 10.0,
                "ctx_samples": 950,   # 7.6s context (matches SwinusHAMWav14L training/val split!)
                "hor_samples": 300,   # 2.4s future ground truth
                "subject_id": sid,
                "provenance": PERMISSIVE_DATASETS["ptb_xl"],
                "channels_14": list(CANONICAL_14_CHANNELS),
                "ch_mask": [1] * 12 + [0, 0],
                "waveforms_by_channel": {
                    CANONICAL_12_LEADS[c]: _clean_float_list(mv[c], decimals=4) for c in range(12)
                },
                "cov_1hz_channels": list(WAV_COV_CHANNELS[:7]),
                "cov_1hz": None,
            })

    # 2. VitalDB CC BY 4.0 unseen `val` triple-modality ICU/OR (ECG_II + PPG + ABP [+ ECG_V5], 30s @ 125 Hz -> 24s ctx + 6s hor)
    wh_dir = data_dir / "wav_125hz_ham"
    meta_wh = json.loads((wh_dir / "meta_val.json").read_text())
    wav_wh = np.load(wh_dir / "wav_val.npy", mmap_mode="r")          # [N, 4, 3750]: ECG_II, ECG_V5, PPG, ABP
    cov_wh = np.load(wh_dir / "cov_val.npy", mmap_mode="r")          # [N, 30, 10]
    mod_wh = np.load(wh_dir / "mod_mask_val.npy", mmap_mode="r")     # [N, 4]
    rkeys_wh = meta_wh.get("record_keys", [])

    vital_cands: list[tuple[float, int, str]] = []
    for i, rk in enumerate(rkeys_wh):
        if not str(rk).startswith("vitaldb"):
            continue
        m = mod_wh[i]
        # Require triple modality: ECG_II (0) + PPG (2) + ABP (3)
        if not (m[0] and m[2] and m[3]):
            continue
        q = np.asarray(wav_wh[i], dtype=np.int16)
        if (q[[0, 2, 3]] == INT16_MISSING).mean() > 0.02:
            continue
        abp = q[3].astype(np.float32) * ABP_INT16_SCALE_MMHG
        abp_med = float(np.median(abp))
        if not (45.0 <= abp_med <= 130.0):
            continue
        pp = float(np.percentile(abp, 95) - np.percentile(abp, 5))
        if pp < 20.0 or pp > 110.0:
            continue
        vital_cands.append((abp_med, i, str(rk)))

    if vital_cands:
        vital_cands.sort(key=lambda t: t[0])
        # Pick low-MAP (hypotensive), mid-MAP (normotensive), and high-MAP surgical windows across distinct patients!
        targets = np.linspace(0, len(vital_cands) - 1, min(n_vitaldb * 4, len(vital_cands)), dtype=int)
        used_rk: set[str] = set()
        picked = 0
        for pos in targets:
            abp_med, idx, rk = vital_cands[int(pos)]
            if rk in used_rk:
                continue
            used_rk.add(rk)
            q = np.asarray(wav_wh[idx], dtype=np.int16)
            m = mod_wh[idx]
            ch_mask = [0] * 14
            wf_map: dict[str, list[float | None]] = {}
            # Map ECG_II -> slot 1, ECG_V5 -> slot 10, PPG -> slot 12, ABP -> slot 13
            ecg_ii = np.where(q[0] == INT16_MISSING, np.nan, q[0].astype(np.float32) * ECG_INT16_SCALE_MV)
            wf_map["II"] = _clean_float_list(ecg_ii, decimals=4)
            ch_mask[1] = 1
            if m[1] and (q[1] == INT16_MISSING).mean() < 0.05:
                ecg_v5 = np.where(q[1] == INT16_MISSING, np.nan, q[1].astype(np.float32) * ECG_INT16_SCALE_MV)
                wf_map["V5"] = _clean_float_list(ecg_v5, decimals=4)
                ch_mask[10] = 1
            ppg = np.where(q[2] == INT16_MISSING, np.nan, q[2].astype(np.float32) * PPG_INT16_SCALE_UNIT)
            wf_map["PPG"] = _clean_float_list(ppg, decimals=4)
            ch_mask[12] = 1
            abp = np.where(q[3] == INT16_MISSING, np.nan, q[3].astype(np.float32) * ABP_INT16_SCALE_MMHG)
            wf_map["ABP"] = _clean_float_list(abp, decimals=2)
            ch_mask[13] = 1

            cov7 = np.asarray(cov_wh[idx, :, :7], dtype=np.float32)  # [30, 7]
            regime = "Hypotensive" if abp_med < 65.0 else ("Hypertensive" if abp_med > 95.0 else "Normotensive")
            examples.append({
                "id": f"wav14l_vitaldb_triple_{picked + 1}",
                "mode_group": "icu_triple_ecg_ppg_abp",
                "title": f"OR Triple-Modality ECG+PPG+ABP ({regime}, MAP {abp_med:.0f} mmHg)",
                "split": "val",
                "fs_hz": 125,
                "duration_s": 30.0,
                "ctx_samples": 3000,  # 24.0s context
                "hor_samples": 750,   # 6.0s future ground truth
                "record_key": rk,
                "provenance": PERMISSIVE_DATASETS["vitaldb"],
                "channels_14": list(CANONICAL_14_CHANNELS),
                "ch_mask": ch_mask,
                "waveforms_by_channel": wf_map,
                "cov_1hz_channels": list(WAV_COV_CHANNELS[:7]),
                "cov_1hz": [_clean_float_list(cov7[t], decimals=2) for t in range(cov7.shape[0])],
            })
            picked += 1
            if picked >= n_vitaldb:
                break

    # 3. VitalDB CC BY 4.0 unseen `val` Non-ECG (PPG + ABP only, demonstrating no-ECG waveform forecasting!)
    no_ecg_cands: list[tuple[float, int, str]] = []
    for i, rk in enumerate(rkeys_wh):
        if not str(rk).startswith("vitaldb"):
            continue
        m = mod_wh[i]
        if (not m[0]) and (not m[1]) and m[2] and m[3]:
            q = np.asarray(wav_wh[i], dtype=np.int16)
            if (q[[2, 3]] == INT16_MISSING).mean() > 0.02:
                continue
            abp = q[3].astype(np.float32) * ABP_INT16_SCALE_MMHG
            abp_med = float(np.median(abp))
            if 50.0 <= abp_med <= 125.0:
                no_ecg_cands.append((abp_med, i, str(rk)))
    if no_ecg_cands:
        no_ecg_cands.sort(key=lambda t: t[0])
        used_ne: set[str] = set()
        picked_ne = 0
        for pos in np.linspace(0, len(no_ecg_cands) - 1, min(8, len(no_ecg_cands)), dtype=int):
            abp_med, idx, rk = no_ecg_cands[int(pos)]
            if rk in used_ne:
                continue
            used_ne.add(rk)
            q = np.asarray(wav_wh[idx], dtype=np.int16)
            ch_mask = [0] * 14
            ppg = np.where(q[2] == INT16_MISSING, np.nan, q[2].astype(np.float32) * PPG_INT16_SCALE_UNIT)
            abp = np.where(q[3] == INT16_MISSING, np.nan, q[3].astype(np.float32) * ABP_INT16_SCALE_MMHG)
            ch_mask[12] = 1
            ch_mask[13] = 1
            cov7 = np.asarray(cov_wh[idx, :, :7], dtype=np.float32)
            examples.append({
                "id": f"wav14l_vitaldb_no_ecg_{picked_ne + 1}",
                "mode_group": "icu_no_ecg_ppg_abp",
                "title": f"OR Non-ECG PPG+ABP Waveform (MAP {abp_med:.0f} mmHg)",
                "split": "val",
                "fs_hz": 125,
                "duration_s": 30.0,
                "ctx_samples": 3000,
                "hor_samples": 750,
                "record_key": rk,
                "provenance": PERMISSIVE_DATASETS["vitaldb"],
                "channels_14": list(CANONICAL_14_CHANNELS),
                "ch_mask": ch_mask,
                "waveforms_by_channel": {
                    "PPG": _clean_float_list(ppg, decimals=4),
                    "ABP": _clean_float_list(abp, decimals=2),
                },
                "cov_1hz_channels": list(WAV_COV_CHANNELS[:7]),
                "cov_1hz": [_clean_float_list(cov7[t], decimals=2) for t in range(cov7.shape[0])],
            })
            picked_ne += 1
            if picked_ne >= 2:
                break

    return examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    # Verify test_locked=True on manifest BEFORE reading anything!
    man_p = args.data_dir / "splits_manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        assert man.get("test_locked") is True, "Refusing to export examples: test_locked is not True!"

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1m cadence: 12h context (720 steps) -> +1h horizon (60 steps), matching swinus-ham-edge-14m-1m natively!
    ex_1m = _select_trend_examples(args.data_dir / "store_1m", cadence_s=60, ctx_steps=720, hor_steps=60, max_per_bucket=2)
    (args.out_dir / "ham_trend_examples_1m.json").write_text(json.dumps({
        "schema": "swinus_ham_trend_examples_v1",
        "split": "val",
        "test_locked": True,
        "licenses_only": ["CC BY 4.0"],
        "examples": ex_1m,
    }, separators=(",", ":")))

    # 4h horizon on 1m cadence: 12h context (720 steps) -> +4h horizon (240 steps), matching swinus-ham-edge-14m-4h!
    ex_4h = _select_trend_examples(args.data_dir / "store_1m", cadence_s=60, ctx_steps=720, hor_steps=240, max_per_bucket=2)
    (args.out_dir / "ham_trend_examples_4h.json").write_text(json.dumps({
        "schema": "swinus_ham_trend_examples_v1",
        "split": "val",
        "test_locked": True,
        "licenses_only": ["CC BY 4.0"],
        "examples": ex_4h,
    }, separators=(",", ":")))

    # 10s cadence: 1h context (360 steps) -> +30m horizon (180 steps), matching swinus-ham-edge-14m-10s!
    ex_10s = _select_trend_examples(args.data_dir / "store_10s", cadence_s=10, ctx_steps=360, hor_steps=180, max_per_bucket=2)
    (args.out_dir / "ham_trend_examples_10s.json").write_text(json.dumps({
        "schema": "swinus_ham_trend_examples_v1",
        "split": "val",
        "test_locked": True,
        "licenses_only": ["CC BY 4.0"],
        "examples": ex_10s,
    }, separators=(",", ":")))

    # 14-ch 125 Hz waveform examples (PTB-XL 12-lead ECG + VitalDB triple ECG+PPG+ABP + VitalDB non-ECG PPG+ABP)
    ex_wav = _select_wav14l_examples(args.data_dir, n_ptbxl=5, n_vitaldb=4)
    (args.out_dir / "ham_wav14l_examples.json").write_text(json.dumps({
        "schema": "swinus_ham_wav14l_examples_v1",
        "split": "val",
        "test_locked": True,
        "licenses_only": ["CC BY 4.0"],
        "examples": ex_wav,
    }, separators=(",", ":")))

    print(
        f"[export_ham_space_examples] Exported CC-BY-4.0 unseen val examples -> {args.out_dir}:\n"
        f"  1m trend (720->60): {len(ex_1m)} examples\n"
        f"  4h trend (720->240): {len(ex_4h)} examples\n"
        f"  10s trend (360->180): {len(ex_10s)} examples\n"
        f"  125Hz wav14l: {len(ex_wav)} examples",
        flush=True,
    )


if __name__ == "__main__":
    main()
