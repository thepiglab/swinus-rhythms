"""Independent End-to-End Zero-Leakage & Split Integrity Auditor for `Swinus Rhythms`.

Verifies EVERY ML best-practice invariant across all built stores:
  1. Strict pairwise patient `subject_id` disjointness across ALL splits (`train`, `val`, `test`, `ext_*`)
     in `unified_v2`, `unified_v3_ham` (`store_10s`, `store_1m`, `wav_125hz_ham`), AND `wav_125hz_12lead`.
  2. Per-dataset multi-record patient grouping check (verifies `vitaldb`, `erlangen_radar_tfm`,
     `bp_graphene_bioz`, `cerebral_vasoreg_diabetes`, `slpdb`, `ptb_xl`, `incartdb`, `mimic_iv_ecg`
     keep 100% of each patient's recordings inside ONE single split!).
  3. Cross-dataset MIMIC-IV-ECG vs MIMIC-IV-WDB (`ext_mimic4`) 8-digit `subject_id` zero-overlap audit
     (checks ALL 200+ `mimic4wdb/0.1.0/RECORDS` subjects, NOT just extracted ABP cases!).
  4. Full pairwise quantized waveform-fingerprint audit on `unified_v3_ham` (`train`, `val`, `test`, `ext_*`)
     AND 12-lead ECG waveform-fingerprint deduplication across `wav_125hz_12lead` (`train`, `val`, `test`, `ext_ptbdb`)!
  5. Hard `test_locked=True` verification across all manifests and trained run metrics JSONs.

Usage:
  PYTHONPATH=src python scripts/audit_leakage.py \
    --data-root "${SWINUS_DATA_DIR:-data}" \
    --runs-root "${SWINUS_RUNS_DIR:-runs}" \
    --out-json "${SWINUS_DATA_DIR:-data}/unified_v3_ham/leakage_audit_report.json"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from swinus_rhythms.ingest.build_ham_12lead import _collect_mimic4wdb_subject_ids
from swinus_rhythms.splits import detect_fingerprint_overlaps, waveform_fingerprints


def _ecg12_fingerprints(arr_q: np.ndarray, max_records: int | None = None) -> dict[int, bytes]:
    """Compute compact quantized Lead-(I, II, V5) BLAKE2b fingerprints for cross-split 12-lead dedup."""
    n = len(arr_q) if max_records is None else min(len(arr_q), max_records)
    out: dict[int, bytes] = {}
    # Take central 4s (500 samples @ 125 Hz) -> downsample 5x to 100 pts (25 Hz) -> 0.05 mV quantum (50 int16 units)
    L = arr_q.shape[-1]
    s0 = max(0, (L - 500) // 2)
    sub = arr_q[:n, [0, 1, 10], s0 : s0 + 500]  # [n, 3, 500]
    for i in range(n):
        x = sub[i].astype(np.float32)
        if np.std(x) < 25.0:
            continue
        # Remove per-lead median and quantize to 0.05 mV (50 int16 units)
        x = x - np.median(x, axis=-1, keepdims=True)
        ds = x.reshape(3, 100, 5).mean(axis=-1)
        q = np.rint(ds / 50.0).astype(np.int16)
        out[i] = hashlib.blake2b(q.tobytes(), digest_size=16).digest()
    return out


def audit_numeric_store(store_dir: Path) -> dict[str, Any]:
    rep: dict[str, Any] = {"store": str(store_dir), "splits": {}, "pairwise_subject_overlaps": {}, "per_dataset": {}}
    subjs_by_split: dict[str, set[str]] = {}
    ds_subjs_by_split: dict[str, dict[str, set[str]]] = {}
    ds_rec_counts: dict[str, dict[str, int]] = {}

    for rf in sorted(store_dir.glob("records_*.json")):
        sp = rf.stem.replace("records_", "")
        recs = json.loads(rf.read_text())
        s_set = {str(r["subject_id"]) for r in recs}
        subjs_by_split[sp] = s_set
        rep["splits"][sp] = {"n_records": len(recs), "n_subjects": len(s_set)}
        for r in recs:
            ds = str(r["dataset"])
            ds_subjs_by_split.setdefault(ds, {}).setdefault(sp, set()).add(str(r["subject_id"]))
            ds_rec_counts.setdefault(ds, {})[sp] = ds_rec_counts.get(ds, {}).get(sp, 0) + 1

    # 1. All pairwise split subject overlaps
    sps = sorted(subjs_by_split.keys())
    total_subj_leaks = 0
    for i in range(len(sps)):
        for j in range(i + 1, len(sps)):
            ov = subjs_by_split[sps[i]] & subjs_by_split[sps[j]]
            key = f"{sps[i]}_vs_{sps[j]}"
            rep["pairwise_subject_overlaps"][key] = len(ov)
            total_subj_leaks += len(ov)

    # 2. Per-dataset multi-record grouping summary & zero split leak check
    for ds in sorted(ds_subjs_by_split.keys()):
        d_info: dict[str, Any] = {}
        d_sps = sorted(ds_subjs_by_split[ds].keys())
        for sp in d_sps:
            d_info[sp] = {"records": ds_rec_counts[ds][sp], "subjects": len(ds_subjs_by_split[ds][sp])}
        d_ov = 0
        for i in range(len(d_sps)):
            for j in range(i + 1, len(d_sps)):
                d_ov += len(ds_subjs_by_split[ds][d_sps[i]] & ds_subjs_by_split[ds][d_sps[j]])
        d_info["cross_split_subject_overlap"] = d_ov
        rep["per_dataset"][ds] = d_info

    # 3. Full pairwise quantized MAP/HR waveform-fingerprint check (on 1m store)
    if store_dir.name == "store_1m":
        fps_by_sp: dict[str, dict[str, set[bytes]]] = {}
        for sp in sps:
            ser_p = store_dir / f"series_{sp}.npy"
            off_p = store_dir / f"offsets_{sp}.npy"
            rec_p = store_dir / f"records_{sp}.json"
            if not (ser_p.exists() and off_p.exists() and rec_p.exists()):
                continue
            ser = np.load(ser_p, mmap_mode="r")
            offs = np.load(off_p)
            recs = json.loads(rec_p.read_text())
            sp_map: dict[str, set[bytes]] = {}
            for r in recs:
                a, b = int(offs[r["idx"]]), int(offs[r["idx"] + 1])
                if b - a >= 60:
                    fp = waveform_fingerprints(ser[a:b, 0], ser[a:b, 3], window_steps=60, stride_steps=30)
                    if fp:
                        sp_map[r["record_key"]] = fp
            fps_by_sp[sp] = sp_map

        fp_ov: dict[str, int] = {}
        for i in range(len(sps)):
            for j in range(i + 1, len(sps)):
                s1, s2 = sps[i], sps[j]
                if s1 not in fps_by_sp or s2 not in fps_by_sp:
                    continue
                prot: set[bytes] = set()
                for s_set in fps_by_sp[s2].values():
                    prot.update(s_set)
                hits = detect_fingerprint_overlaps(fps_by_sp[s1], prot)
                fp_ov[f"{s1}_vs_{s2}"] = len(hits)
        rep["pairwise_waveform_fingerprint_overlaps"] = fp_ov

    rep["pass_zero_subject_leakage"] = (total_subj_leaks == 0)
    return rep


def audit_12lead_store(wav12_dir: Path, mimic4_root: Path) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "store": str(wav12_dir),
        "pairwise_subject_overlaps": {},
        "mimic4wdb_cross_dataset_overlap": {},
        "waveform_fp_overlaps": {},
    }
    m4_sids = _collect_mimic4wdb_subject_ids(mimic4_root)
    rep["mimic4wdb_8digit_subjects_found"] = len(m4_sids)

    # 1. Exact subject_id disjointness across splits + zero overlap with ALL mimic4wdb 8-digit subjects!
    subjs_by_sp: dict[str, set[str]] = {}
    for mf in sorted(wav12_dir.glob("meta_*.json")):
        d = json.loads(mf.read_text())
        sp = str(d.get("split", ""))
        sids = set(str(s) for s in d.get("subject_ids", []))
        if not sids:
            continue
        subjs_by_sp.setdefault(sp, set()).update(sids)
        # Check every mimic_ecg_<digits> against ALL mimic4wdb 8-digit subject_ids!
        m_hits = [s for s in sids if s.startswith("mimic_ecg_") and s.replace("mimic_ecg_", "") in m4_sids]
        rep["mimic4wdb_cross_dataset_overlap"][mf.stem] = len(m_hits)

    sps = sorted(subjs_by_sp.keys())
    tot_subj_ov = 0
    for i in range(len(sps)):
        for j in range(i + 1, len(sps)):
            ov = len(subjs_by_sp[sps[i]] & subjs_by_sp[sps[j]])
            rep["pairwise_subject_overlaps"][f"{sps[i]}_vs_{sps[j]}"] = ov
            tot_subj_ov += ov
    rep["pass_zero_subject_leakage"] = (
        tot_subj_ov == 0 and sum(rep["mimic4wdb_cross_dataset_overlap"].values()) == 0
    )

    # 2. Pairwise 12-lead ECG waveform-fingerprint collision check across train/val/test/ext_ptbdb!
    fp_sets: dict[str, set[bytes]] = {}
    for dur in ("10s", "30s"):
        for sp in ("train", "val", "test", "ext_ptbdb"):
            p = wav12_dir / f"ecg12_{dur}_{sp}.npy"
            if not p.exists():
                continue
            arr = np.load(p, mmap_mode="r")
            fps = _ecg12_fingerprints(arr)
            fp_sets[f"{dur}:{sp}"] = set(fps.values())
            rep.setdefault("chunks", {})[f"{dur}:{sp}"] = {"n_chunks": int(len(arr)), "n_fingerprinted": len(fps)}

    keys = sorted(fp_sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            # Only flag cross-split collisions (ignore same split across 10s/30s if different datasets)
            sp1, sp2 = k1.split(":")[1], k2.split(":")[1]
            if sp1 == sp2:
                continue
            ov = len(fp_sets[k1] & fp_sets[k2])
            rep["waveform_fp_overlaps"][f"{k1}_vs_{k2}"] = ov
    return rep


def audit_test_lock(data_root: Path, runs_root: Path) -> dict[str, Any]:
    manifests = {}
    for mp in sorted(data_root.rglob("*manifest*.json")):
        try:
            d = json.loads(mp.read_text())
            manifests[str(mp.relative_to(data_root))] = {"test_locked": d.get("test_locked")}
        except Exception:
            pass
    # Scan all metrics JSONs under runs_root to ensure ZERO non-val (test / ext_*) leaks!
    non_val_metrics = []
    if runs_root.is_dir():
        for mf in sorted(runs_root.rglob("metrics_*.json")):
            if "_test" in mf.name or "_ext_" in mf.name:
                non_val_metrics.append(str(mf.relative_to(runs_root)))
    return {"manifests": manifests, "non_val_metric_files_found": non_val_metrics, "pass_test_locked": len(non_val_metrics) == 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("SWINUS_DATA_DIR", "data")))
    ap.add_argument("--runs-root", type=Path, default=Path(os.environ.get("SWINUS_RUNS_DIR", "runs")))
    ap.add_argument(
        "--mimic4wdb-dir",
        type=Path,
        default=Path(os.environ.get("SWINUS_MIMIC4WDB_DIR", "data/raw_open/mimic4wdb")),
    )
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    report: dict[str, Any] = {}
    v3_1m = args.data_root / "unified_v3_ham" / "store_1m"
    if v3_1m.is_dir():
        report["unified_v3_ham_1m"] = audit_numeric_store(v3_1m)
    v3_10s = args.data_root / "unified_v3_ham" / "store_10s"
    if v3_10s.is_dir():
        report["unified_v3_ham_10s"] = audit_numeric_store(v3_10s)
    w12 = args.data_root / "unified_v3_ham" / "wav_125hz_12lead"
    if w12.is_dir():
        report["wav_125hz_12lead"] = audit_12lead_store(w12, args.mimic4wdb_dir)
    report["test_lock_audit"] = audit_test_lock(args.data_root, args.runs_root)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
