"""Curate strictly permissively licensed (CC BY 4.0) unseen `val`-only 44-channel causal clinical
examples from `unified_v4_causal` for the `Swinus Rhythms HAM-v2` browser Rust-WASM (`SWH3`) demo
& Hugging Face Space.

Highlights toggleable causal drivers alongside BP + HR + ECG + bedside vitals:
  - TIVA Anesthesia (`DRUG_PROPOFOL_CT`, `DRUG_PROPOFOL_RATE`, `DRUG_REMI_CT`, `DRUG_REMI_RATE`, `BIS`)
  - Volatile Wash-In & Vasopressors (`ANES_MAC`, `ANES_INSP_AGENT`, `ANES_EXP_AGENT`, `DRUG_VASOPRESSOR`)
  - Ventilator & Preload Coupling (`VENT_PEEP`, `VENT_PIP`, `VENT_TV`, `VENT_FIO2`, `CO_LMIN`, `SVV_PCT`)
  - ICU Peripheral Perfusion & Neuro-Hemodynamics (`PLETH_PERF_INDEX`, `ICP_MEAN`)
  - Non-ECG Hemodynamic Cases (`no_ecg_bp_causal_only`)

Strictly enforces:
  1. `split == "val"` ONLY (NEVER touches `test` or locked external hospital holdouts).
  2. Explicitly whitelisted `CC BY 4.0` datasets ONLY (`vitaldb`, `barcelona`, `erlangen_radar_tfm`).
  3. Full dataset license/DOI provenance and per-channel summaries on every exported case.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from swinus_rhythms.ingest.build_unified_causal import HAM_44_CHANNELS, N_HAM44_CH
from swinus_rhythms.ingest.stream_causal_extra import CAUSAL_20_CHANNELS
from swinus_rhythms.splits import EvaluationGate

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
}

CAUSAL_GROUPS: dict[str, tuple[str, ...]] = {
    "anesthesia_tiva": ("DRUG_PROPOFOL_RATE", "DRUG_PROPOFOL_CT", "DRUG_REMI_RATE", "DRUG_REMI_CT", "DRUG_ROC_RATE", "BIS", "BIS_SR"),
    "anesthesia_volatile": ("ANES_MAC", "ANES_INSP_AGENT", "ANES_EXP_AGENT"),
    "vasoactive_drugs": ("DRUG_VASOPRESSOR", "DRUG_VASODILATOR"),
    "ventilator": ("VENT_PEEP", "VENT_PIP", "VENT_TV", "VENT_FIO2"),
    "cardiac_output_preload": ("CO_LMIN", "SVV_PCT"),
    "perfusion_and_neuro": ("PLETH_PERF_INDEX", "ICP_MEAN"),
}


def _clean_float_list(arr: np.ndarray, decimals: int = 3) -> list[float | None]:
    out: list[float | None] = []
    for v in arr.tolist():
        if v is None or not np.isfinite(v):
            out.append(None)
        else:
            out.append(round(float(v), decimals))
    return out


def _col_active(seg: np.ndarray, idx: int, min_frac: float = 0.20, min_range: float = 0.0) -> bool:
    v = seg[:, idx]
    ok = np.isfinite(v)
    if ok.mean() < min_frac:
        return False
    if min_range > 0.0:
        fin = v[ok]
        return float(np.percentile(fin, 95) - np.percentile(fin, 5)) >= min_range
    return True


def _select_causal_examples(
    store_dir: Path,
    cadence_s: int,
    ctx_steps: int,
    hor_steps: int,
    export_total_steps: int,
    max_per_bucket: int = 2,
) -> list[dict[str, Any]]:
    gate = EvaluationGate(test_locked=True)
    gate.check_allowed("val")

    recs = json.loads((store_dir / "records_val.json").read_text())
    series = np.load(store_dir / "series_val.npy", mmap_mode="r")
    offs = np.load(store_dir / "offsets_val.npy")
    if int(series.shape[1]) != N_HAM44_CH:
        raise ValueError(f"Expected 44 channels in {store_dir}, got {series.shape[1]}")

    min_len = ctx_steps + hor_steps
    candidates: dict[str, list[tuple[float, dict[str, Any]]]] = {
        "or_tiva_propofol_remi_hypotension": [],
        "or_volatile_vasopressor_titration": [],
        "or_co_svv_ventilator_preload": [],
        "icu_perfusion_index_vent_ecg": [],
        "icu_neuro_icp_hemodynamics": [],
        "no_ecg_bp_causal_only": [],
        "autonomic_or_ecg_st_coupling": [],
    }

    for r in recs:
        ds = str(r["dataset"])
        if ds not in PERMISSIVE_DATASETS:
            continue
        a, b = int(offs[r["idx"]]), int(offs[r["idx"] + 1])
        L = b - a
        if L < min_len:
            continue
        seg_full = np.asarray(series[a:b], dtype=np.float32)  # [L, 44]
        win_len = min(L, max(min_len, export_total_steps))

        n_pos = min(4, max(1, (L - win_len) // max(1, hor_steps // 2) + 1))
        starts = np.linspace(0, L - win_len, n_pos, dtype=int).tolist()
        for s0 in starts:
            win = seg_full[s0 : s0 + win_len]
            ctx = win[:ctx_steps]
            fut = win[ctx_steps : ctx_steps + hor_steps]
            map_ctx, map_fut = ctx[:, 0], fut[:, 0]
            hr_ctx, hr_fut = ctx[:, 3], fut[:, 3]
            if np.isfinite(map_ctx).mean() < 0.85 or np.isfinite(map_fut).mean() < 0.88:
                continue
            if np.isfinite(hr_ctx).mean() < 0.80 or np.isfinite(hr_fut).mean() < 0.85:
                continue
            map_all = win[:, 0]
            if float(np.nanpercentile(map_all, 1)) < 38.0 or float(np.nanpercentile(map_all, 99)) > 175.0:
                continue

            n_ecg_ch = sum(1 for c in range(16, 24) if np.isfinite(ctx[:, c]).mean() >= 0.45)
            n_ecg_any = sum(1 for c in range(16, 24) if np.isfinite(win[:, c]).any())
            n_causal = sum(1 for c in range(24, 44) if np.isfinite(win[:, c]).mean() >= 0.25)
            map_ctx_med = float(np.nanmedian(map_ctx[-max(6, ctx_steps // 8) :]))
            map_fut_min = float(np.nanmin(map_fut))
            map_all_min = float(np.nanmin(map_all))
            map_swing = float(np.nanpercentile(map_all, 95) - np.nanpercentile(map_all, 5))
            hr_fut_max = float(np.nanmax(hr_fut))
            st_fut = fut[:, 22]
            st_dev = float(np.nanmax(np.abs(st_fut))) if np.isfinite(st_fut).mean() >= 0.45 else 0.0

            has_ppf_ramp = _col_active(win, 25, 0.25, 0.4) or _col_active(win, 24, 0.25, 5.0)
            has_remi_ramp = _col_active(win, 27, 0.25, 0.5) or _col_active(win, 26, 0.25, 3.0)
            has_bis = _col_active(win, 34, 0.35, 3.0)
            has_vol = _col_active(win, 29, 0.30, 0.3) and _col_active(win, 30, 0.30, 0.2)
            has_vaso = _col_active(win, 31, 0.10, 0.2)
            has_vent = _col_active(win, 36, 0.35, 0.0) and _col_active(win, 37, 0.35, 1.0)
            has_co_svv = _col_active(win, 40, 0.30, 0.3) or _col_active(win, 41, 0.30, 2.0)
            has_pi = _col_active(win, 42, 0.45, 0.4)
            has_icp = _col_active(win, 43, 0.45, 2.0)

            meta = {
                "record_key": r["record_key"],
                "dataset": ds,
                "start_step": int(s0),
                "n_ecg_channels": n_ecg_ch,
                "n_causal_channels": n_causal,
                "map_ctx_tail_mmhg": round(map_ctx_med, 1),
                "map_fut_min_mmhg": round(map_fut_min, 1),
                "map_all_min_mmhg": round(map_all_min, 1),
                "map_swing_mmhg": round(map_swing, 1),
                "hr_fut_max_bpm": round(hr_fut_max, 1),
                "st_fut_max_abs_mv": round(st_dev, 3),
                "win": win,
            }

            if ds == "vitaldb" and (has_ppf_ramp and has_remi_ramp) and map_all_min < 65.0 and n_ecg_ch >= 4:
                score = 3.0 * n_causal + map_swing + (15.0 if map_ctx_med >= 70.0 and map_fut_min < 63.0 else 0.0) + (8.0 if has_bis else 0.0)
                candidates["or_tiva_propofol_remi_hypotension"].append((score, meta))
            if ds == "vitaldb" and (has_vol or has_vaso) and n_causal >= 5:
                score = 3.5 * n_causal + (18.0 if has_vaso else 0.0) + (10.0 if has_vol else 0.0) + map_swing
                candidates["or_volatile_vasopressor_titration"].append((score, meta))
            if ds == "vitaldb" and has_co_svv and has_vent and n_ecg_ch >= 4:
                score = 3.0 * n_causal + map_swing + (12.0 if _col_active(win, 40, 0.3, 0.3) and _col_active(win, 41, 0.3, 2.0) else 0.0)
                candidates["or_co_svv_ventilator_preload"].append((score, meta))
            if ds == "barcelona" and has_pi and n_ecg_ch >= 4:
                score = 3.0 * n_causal + 2.0 * n_ecg_ch + map_swing + (10.0 if has_vent else 0.0) + (10.0 if map_all_min < 65.0 else 0.0)
                candidates["icu_perfusion_index_vent_ecg"].append((score, meta))
            if ds == "barcelona" and has_icp:
                score = 4.0 * n_causal + map_swing + (8.0 if has_pi else 0.0) + 2.0 * n_ecg_ch
                candidates["icu_neuro_icp_hemodynamics"].append((score, meta))
            if n_ecg_any == 0 and map_swing >= 12.0:
                score = 3.0 * n_causal + map_swing + (12.0 if map_all_min < 65.0 else 0.0)
                candidates["no_ecg_bp_causal_only"].append((score, meta))
            if ds == "erlangen_radar_tfm" or (0.10 <= st_dev <= 0.45 and n_ecg_ch >= 6):
                score = (25.0 if ds == "erlangen_radar_tfm" else 50.0 * st_dev) + map_swing + 2.0 * n_causal
                candidates["autonomic_or_ecg_st_coupling"].append((score, meta))

    bucket_titles = {
        "or_tiva_propofol_remi_hypotension": "OR TIVA Anesthesia (Propofol + Remifentanil TCI + BIS) -> Hypotension",
        "or_volatile_vasopressor_titration": "OR Volatile Wash-In + Vasopressor Titration (Sevo + Pressor + Vent)",
        "or_co_svv_ventilator_preload": "OR Cardiac Output, SVV & Ventilator Coupling (CO + SVV + PEEP/PIP)",
        "icu_perfusion_index_vent_ecg": "ICU Continuous Perfusion Index + Ventilator + ECG Hemodynamics",
        "icu_neuro_icp_hemodynamics": "Neuro-ICU Intracranial Pressure (ICP) + Arterial MAP + Perfusion",
        "no_ecg_bp_causal_only": "Non-ECG Hemodynamics & Causal Drivers Only (Zero ECG Leads)",
        "autonomic_or_ecg_st_coupling": "Autonomic Stress / ECG ST-Deviation + Hemodynamic Coupling",
    }

    selected: list[dict[str, Any]] = []
    used_records: set[str] = set()
    for bucket, items in candidates.items():
        items.sort(key=lambda x: x[0], reverse=True)
        picked = 0
        for _, item in items:
            if item["record_key"] in used_records:
                continue
            used_records.add(item["record_key"])
            win = item["win"]
            ds = item["dataset"]
            active_chs = [i for i in range(N_HAM44_CH) if np.isfinite(win[:, i]).any()]
            active_names = [HAM_44_CHANNELS[i] for i in active_chs]
            causal_summary: dict[str, dict[str, float]] = {}
            for ci in range(24, 44):
                col = win[:, ci]
                ok = np.isfinite(col)
                if ok.any():
                    fin = col[ok]
                    causal_summary[HAM_44_CHANNELS[ci]] = {
                        "coverage": round(float(ok.mean()), 3),
                        "min": round(float(np.min(fin)), 2),
                        "median": round(float(np.median(fin)), 2),
                        "max": round(float(np.max(fin)), 2),
                    }
            selected.append({
                "id": f"hamv2_{cadence_s}s_{bucket}_{picked + 1}",
                "bucket": bucket,
                "title": bucket_titles[bucket],
                "schema": "unified_v4_causal",
                "split": "val",
                "cadence_s": cadence_s,
                "ctx_steps": ctx_steps,
                "hor_steps": hor_steps,
                "total_steps": int(win.shape[0]),
                "default_origin_step": ctx_steps,
                "record_key": item["record_key"],
                "provenance": PERMISSIVE_DATASETS[ds],
                "summary": {
                    "map_ctx_tail_mmhg": item["map_ctx_tail_mmhg"],
                    "map_fut_min_mmhg": item["map_fut_min_mmhg"],
                    "map_all_min_mmhg": item["map_all_min_mmhg"],
                    "map_swing_mmhg": item["map_swing_mmhg"],
                    "hr_fut_max_bpm": item["hr_fut_max_bpm"],
                    "st_fut_max_abs_mv": item["st_fut_max_abs_mv"],
                    "n_ecg_channels": item["n_ecg_channels"],
                    "n_causal_channels": item["n_causal_channels"],
                    "active_channels": active_names,
                    "active_causal_drivers": causal_summary,
                },
                "channels_44": list(HAM_44_CHANNELS),
                "causal_groups": {k: list(v) for k, v in CAUSAL_GROUPS.items()},
                "series_by_channel": {
                    HAM_44_CHANNELS[i]: _clean_float_list(win[:, i], decimals=3) for i in active_chs
                },
            })
            picked += 1
            if picked >= max_per_bucket:
                break
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to unified_v4_causal directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-per-bucket", type=int, default=2)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bundles = [
        ("10s", args.data_dir / "store_10s", 10, 360, 180, 900),   # 2.5h rolling playback @ 10s
        ("1m", args.data_dir / "store_1m", 60, 360, 60, 480),      # 8.0h rolling playback @ 1m
        ("4h", args.data_dir / "store_1m", 60, 360, 240, 660),     # 11.0h rolling playback @ 1m
    ]
    manifest: dict[str, Any] = {
        "schema": "unified_v4_causal",
        "license_policy": "CC BY 4.0 ONLY (unseen val split only; test_locked=True)",
        "channels_44": list(HAM_44_CHANNELS),
        "causal_20_channels": list(CAUSAL_20_CHANNELS),
        "causal_groups": {k: list(v) for k, v in CAUSAL_GROUPS.items()},
        "bundles": {},
    }
    for tag, sdir, cad_s, ctx_s, hor_s, tot_s in bundles:
        exs = _select_causal_examples(
            store_dir=sdir, cadence_s=cad_s, ctx_steps=ctx_s, hor_steps=hor_s,
            export_total_steps=tot_s, max_per_bucket=args.max_per_bucket,
        )
        out_p = args.out_dir / f"ham_v2_causal_examples_{tag}.json"
        out_p.write_text(json.dumps({"bundle": tag, "examples": exs}, separators=(",", ":")) + "\n")
        mb = round(out_p.stat().st_size / 1e6, 2)
        manifest["bundles"][tag] = {
            "file": out_p.name,
            "size_mb": mb,
            "n_examples": len(exs),
            "buckets": sorted({e["bucket"] for e in exs}),
            "ids": [e["id"] for e in exs],
        }
        print(f"[HAM-v2 SPACE EXAMPLES {tag}] n={len(exs)} size={mb:.2f} MB -> {out_p.name}", flush=True)

    (args.out_dir / "manifest_ham_v2_causal.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("MANIFEST:", json.dumps(manifest["bundles"], indent=2), flush=True)


if __name__ == "__main__":
    main()
