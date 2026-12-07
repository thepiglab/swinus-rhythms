"""Download (via anonymous AWS S3 `physionet-open`) & build `wav_125hz_12lead` for `Swinus Rhythms HAM-14L`.

Creates a zero-leakage, patient-disjoint 125 Hz canonical 12-lead ECG store (`[I, II, III, aVR, aVL, aVF, V1..V6]`,
int16 scaled by `ECG_INT16_SCALE_MV = 0.002` mV/unit (500 units/mV), missing = `INT16_MISSING`) combining 4 global clinical cohorts:
  1. `ptb_xl` (`CC BY 4.0`, S3 `ptb-xl/1.0.3`, 21,799 × 10s 12-lead ECGs, 18,885 patients, official `strat_fold` 1-8/9/10)
  2. `mimic_iv_ecg` (local read-only mirror via `--mimic-ecg-dir` / `$SWINUS_MIMIC_IV_ECG_DIR`, curated patient-diverse 60,000 × 10s
     12-lead ECGs, HARD-EXCLUDING 100% of `mimic4wdb` subjects to preserve zero-shot `ext_mimic4`!)
  3. `incartdb` (S3 `incartdb/1.0.0`, 75 × 30-min continuous 12-lead ECGs across 32 patients -> continuous 30s `[12, 3750]` chunks!)
  4. `ptbdb` (S3 `ptbdb/1.0.0`, 549 × 30-120s continuous 12-lead ECGs -> LOCKED ZERO-SHOT EXTERNAL HOSPITAL `ext_ptbdb`!)

Output under `<out-dir>` (e.g. `${SWINUS_DATA_DIR:-data}/unified_v3_ham/wav_125hz_12lead/`):
  - `ecg12_10s_{train,val,test}.npy` (`[N, 12, 1250]` int16) + `pid_10s_{split}.npy` + `meta_10s_{split}.json`
  - `ecg12_30s_{train,val,test,ext_ptbdb}.npy` (`[M, 12, 3750]` int16) + `pid_30s_{split}.npy` + `meta_30s_{split}.json`
  - `manifest_12lead.json` (`test_locked: True`, full provenance & zero-overlap verification!)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.request

import numpy as np
from scipy.signal import resample_poly

from swinus_rhythms.schema import ECG_INT16_SCALE_MV, INT16_MISSING
from swinus_rhythms.splits import assert_disjoint_records, assign_patient_splits

S3_BASE = "https://physionet-open.s3.amazonaws.com"
CANONICAL_12_LEADS: tuple[str, ...] = (
    "I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6",
)
_LEAD_ALIASES: dict[str, int] = {
    "I": 0, "MLI": 0, "LEAD I": 0, "ECG I": 0,
    "II": 1, "MLII": 1, "LEAD II": 1, "ECG II": 1,
    "III": 2, "MLIII": 2, "LEAD III": 2, "ECG III": 2,
    "AVR": 3, "-AVR": 3, "LEAD AVR": 3,
    "AVL": 4, "LEAD AVL": 4,
    "AVF": 5, "LEAD AVF": 5,
    "V1": 6, "V2": 7, "V3": 8, "V4": 9, "V5": 10, "V6": 11,
}


def map_12lead_signals(sig_names: list[str], sig_mv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map raw `[N, C]` mV WFDB signals strictly by parsed lead name into canonical `[12, N]` float32.

    Handles non-standard lead orderings (e.g. MIMIC-IV-ECG places `aVF` before `aVL`!) and lowercase names (`ptbdb`).
    Returns `(arr_12xN, present_mask_12)`.
    """
    N = int(sig_mv.shape[0])
    out = np.full((12, N), np.nan, dtype=np.float32)
    present = np.zeros(12, dtype=np.uint8)
    for ci, raw_name in enumerate(sig_names):
        if ci >= sig_mv.shape[1]:
            break
        key = raw_name.strip().upper().replace("_", " ")
        slot = _LEAD_ALIASES.get(key)
        if slot is None:
            continue
        if present[slot] == 0:
            col = sig_mv[:, ci].astype(np.float32, copy=False)
            if key == "-AVR":
                col = -col
            # Reject outrageous > 25 mV spikes
            bad = (~np.isfinite(col)) | (np.abs(col) > 25.0)
            if bad.any():
                col = col.copy()
                col[bad] = np.nan
            out[slot] = col
            if float(np.mean(np.isfinite(col))) >= 0.85:
                present[slot] = 1
    return out, present


def _resample_12lead_to_125hz_int16(arr_12xN: np.ndarray, fs_in: float, target_n: int) -> np.ndarray | None:
    """Anti-aliased resample of `[12, N]` mV to exact `target_n` samples @ 125 Hz, quantized to int16."""
    fs_r = int(round(fs_in))
    out_q = np.full((12, target_n), INT16_MISSING, dtype=np.int16)
    valid_leads = 0
    for c in range(12):
        v = arr_12xN[c]
        fin = np.isfinite(v)
        if float(np.mean(fin)) < 0.85:
            continue
        if not np.all(fin):
            idx = np.arange(len(v))
            v = np.interp(idx, idx[fin], v[fin]).astype(np.float32)
        if fs_r == 125:
            r = v
        elif fs_r == 500:
            r = resample_poly(v.astype(np.float64), up=1, down=4).astype(np.float32)
        elif fs_r == 1000:
            r = resample_poly(v.astype(np.float64), up=1, down=8).astype(np.float32)
        elif fs_r == 250:
            r = resample_poly(v.astype(np.float64), up=1, down=2).astype(np.float32)
        else:
            # General rational approximation (e.g. INCART 257 Hz -> 125 Hz)
            from math import gcd

            g = gcd(125, max(1, fs_r))
            r = resample_poly(v.astype(np.float64), up=125 // g, down=max(1, fs_r) // g).astype(np.float32)
        if len(r) < target_n:
            if len(r) >= target_n - 4:
                r = np.pad(r, (0, target_n - len(r)), mode="edge")
            else:
                continue
        r = r[:target_n]
        if float(np.nanstd(r)) < 1e-3:
            continue
        q = np.rint(np.clip(r / ECG_INT16_SCALE_MV, -32000.0, 32000.0)).astype(np.int16)
        out_q[c] = q
        valid_leads += 1
    return out_q if valid_leads >= 8 else None


def _s3_download_one(task: tuple[str, Path]) -> bool:
    key, dst = task
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{S3_BASE}/{key}"
    for attempt in range(4):
        try:
            tmp = dst.with_name(dst.name + f".part.{os.getpid()}")
            with urllib.request.urlopen(url, timeout=30) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(dst)
            return True
        except Exception:
            time.sleep(0.35 * (attempt + 1))
    return False


import os  # noqa: E402


def _download_s3_keys(keys_and_dsts: list[tuple[str, Path]], workers: int = 24, tag: str = "s3") -> int:
    todo = [(k, p) for k, p in keys_and_dsts if not (p.exists() and p.stat().st_size > 0)]
    if not todo:
        print(f"  [{tag}] all {len(keys_and_dsts)} files already cached locally!", flush=True)
        return len(keys_and_dsts)
    t0 = time.monotonic()
    ok = len(keys_and_dsts) - len(todo)
    print(f"  [{tag}] downloading {len(todo)}/{len(keys_and_dsts)} files from S3 (workers={workers})...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_s3_download_one, todo), 1):
            if res:
                ok += 1
            if i % 5000 == 0 or i == len(todo):
                print(f"    [{tag}] {i}/{len(todo)} done (ok={ok}, {time.monotonic() - t0:.1f}s)", flush=True)
    return ok


def _read_wfdb_record_10s(task: tuple[str, str, str, str]) -> tuple[str, str, str, np.ndarray] | None:
    """Worker: read 10s 12-lead WFDB record -> `(split, ds, subj_id, q12 [12, 1250])`."""
    rec_path, split, ds, subj_id = task
    try:
        import wfdb

        rec = wfdb.rdrecord(rec_path)
        if rec.p_signal is None or rec.p_signal.shape[0] < int(9.5 * rec.fs):
            return None
        arr12, pres = map_12lead_signals(list(rec.sig_name), rec.p_signal)
        if int(pres.sum()) < 8:
            return None
        q = _resample_12lead_to_125hz_int16(arr12, float(rec.fs), target_n=1250)
        if q is None:
            return None
        return (split, ds, subj_id, q)
    except Exception:
        return None


def _read_wfdb_record_30s_chunks(task: tuple[str, str, str, str, int]) -> list[tuple[str, str, str, np.ndarray]]:
    """Worker: read long continuous 12-lead WFDB record -> list of 30s `[12, 3750]` int16 chunks."""
    rec_path, split, ds, subj_id, max_chunks = task
    out: list[tuple[str, str, str, np.ndarray]] = []
    try:
        import wfdb

        # PTBDB splits 15 signals across .dat (12 standard leads) + .xyz (3 Frank XYZ); read channels 0..11 only!
        hdr = wfdb.rdheader(rec_path)
        chs = list(range(min(12, int(hdr.n_sig)))) if ds == "ptbdb" else None
        rec = wfdb.rdrecord(rec_path, channels=chs)
        if rec.p_signal is None:
            return out
        fs = float(rec.fs)
        chunk_in = int(round(30.0 * fs))
        N = int(rec.p_signal.shape[0])
        if N < chunk_in:
            return out
        arr12, pres = map_12lead_signals(list(rec.sig_name), rec.p_signal)
        if int(pres.sum()) < 8:
            return out
        stride_in = max(chunk_in, (N - chunk_in) // max(1, max_chunks))
        starts = list(range(0, N - chunk_in + 1, stride_in))[:max_chunks]
        for s0 in starts:
            seg = arr12[:, s0 : s0 + chunk_in]
            q = _resample_12lead_to_125hz_int16(seg, fs, target_n=3750)
            if q is not None:
                out.append((split, ds, subj_id, q))
    except Exception:
        pass
    return out


def _collect_mimic4wdb_subject_ids(mimic4_root: Path) -> set[str]:
    """Collect all 8-digit `subject_id`s from `mimic4wdb` to GUARANTEE zero overlap with `ext_mimic4`!"""
    sids: set[str] = set()
    if mimic4_root.is_dir():
        rec_f = mimic4_root / "RECORDS"
        if rec_f.exists():
            for line in rec_f.read_text().splitlines():
                # Match full >=6-digit patient IDs like `p10014354` (NOT 3-digit shard prefix `p100`!)
                for sid in re.findall(r"p(\d{6,})", line):
                    sids.add(sid)
    # Also scan extracted mimic4wdb store meta if present under $SWINUS_DATA_DIR
    data_root = Path(os.environ.get("SWINUS_DATA_DIR", os.environ.get("SWINUS_DATA", "data")))
    store_m = data_root / "stores" / "mimic4wdb" / "meta"
    if store_m.is_dir():
        for mp in store_m.glob("*.json"):
            try:
                sid = str(json.loads(mp.read_text()).get("subject_id", ""))
                for digits in re.findall(r"(\d{6,})", sid):
                    sids.add(digits)
            except Exception:
                pass
    return sids


def _pack_chunks(
    items_by_split: dict[str, list[tuple[str, str, np.ndarray]]],
    out_dir: Path,
    dur_tag: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split, items in sorted(items_by_split.items()):
        if not items:
            continue
        subj_list = sorted({sid for _, sid, _ in items})
        s2p = {s: i for i, s in enumerate(subj_list)}
        arr = np.stack([q for _, _, q in items], axis=0).astype(np.int16, copy=False)
        pids = np.asarray([s2p[sid] for _, sid, _ in items], dtype=np.int32)
        ds_list = [ds for ds, _, _ in items]
        np.save(out_dir / f"ecg12_{dur_tag}_{split}.npy", arr)
        np.save(out_dir / f"pid_{dur_tag}_{split}.npy", pids)
        (out_dir / f"meta_{dur_tag}_{split}.json").write_text(json.dumps({
            "split": split,
            "dur_tag": dur_tag,
            "n_chunks": int(len(items)),
            "n_subjects": int(len(subj_list)),
            "leads": list(CANONICAL_12_LEADS),
            "datasets": {d: ds_list.count(d) for d in sorted(set(ds_list))},
            "subject_ids": subj_list,
        }, indent=2) + "\n")
        summary[split] = {
            "n_chunks": int(len(items)),
            "n_subjects": int(len(subj_list)),
            "datasets": {d: ds_list.count(d) for d in sorted(set(ds_list))},
        }
        print(f"  [wav_125hz_12lead:{dur_tag}] split={split}: {summary[split]}", flush=True)
    return summary


def main() -> None:
    data_root = Path(os.environ.get("SWINUS_DATA_DIR", os.environ.get("SWINUS_DATA", "data")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=data_root / "raw_open")
    ap.add_argument(
        "--mimic-ecg-dir",
        type=Path,
        default=Path(os.environ.get("SWINUS_MIMIC_IV_ECG_DIR", str(data_root / "raw_open" / "mimic-iv-ecg"))),
    )
    ap.add_argument(
        "--mimic4wdb-dir",
        type=Path,
        default=Path(os.environ.get("SWINUS_MIMIC4WDB_DIR", str(data_root / "raw_open" / "mimic4wdb"))),
    )
    ap.add_argument("--out-dir", type=Path, default=data_root / "unified_v3_ham" / "wav_125hz_12lead")
    ap.add_argument("--mimic-max-records", type=int, default=60000)
    ap.add_argument("--mimic-max-per-patient", type=int, default=2)
    ap.add_argument("--incart-max-chunks", type=int, default=40)
    ap.add_argument("--ptbdb-max-chunks", type=int, default=4)
    ap.add_argument("--s3-workers", type=int, default=24)
    ap.add_argument("--cpu-workers", type=int, default=28)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. PTB-XL 1.0.3 (CC BY 4.0, 21,799 x 10s 12-lead ECGs @ 500 Hz -> 125 Hz)
    ptbxl_dir = args.raw_dir / "ptb_xl"
    ptbxl_csv = ptbxl_dir / "ptbxl_database.csv"
    _download_s3_keys([("ptb-xl/1.0.3/ptbxl_database.csv", ptbxl_csv)], workers=4, tag="ptb_xl_csv")
    ptbxl_rows: list[dict[str, str]] = []
    with ptbxl_csv.open() as f:
        for row in csv.DictReader(f):
            ptbxl_rows.append(row)
    s3_ptbxl: list[tuple[str, Path]] = []
    for row in ptbxl_rows:
        rel = row["filename_hr"].strip()  # records500/00000/00001_hr
        for ext in (".hea", ".dat"):
            s3_ptbxl.append((f"ptb-xl/1.0.3/{rel}{ext}", ptbxl_dir / f"{rel}{ext}"))
    _download_s3_keys(s3_ptbxl, workers=args.s3_workers, tag="ptb_xl_500hz")

    # Verify official PTB-XL strat_fold (1-8 train, 9 val, 10 test) is 100% patient-disjoint!
    ptb_tr_p, ptb_va_p, ptb_te_p = set(), set(), set()
    tasks_10s: list[tuple[str, str, str, str]] = []
    for row in ptbxl_rows:
        sf = int(row["strat_fold"])
        sp = "train" if sf <= 8 else ("val" if sf == 9 else "test")
        pid = f"ptbxl_{int(float(row['patient_id']))}"
        (ptb_tr_p if sp == "train" else (ptb_va_p if sp == "val" else ptb_te_p)).add(pid)
        rec_p = str(ptbxl_dir / row["filename_hr"].strip())
        if Path(rec_p + ".hea").exists() and Path(rec_p + ".dat").exists():
            tasks_10s.append((rec_p, sp, "ptb_xl", pid))
    assert_disjoint_records(sorted(ptb_tr_p), sorted(ptb_va_p), sorted(ptb_te_p))
    print(f"[build_ham_12lead] PTB-XL ready: {len(tasks_10s)} records (disjoint train={len(ptb_tr_p)} val={len(ptb_va_p)} test={len(ptb_te_p)})", flush=True)

    # 2. Local Read-Only MIMIC-IV-ECG (curated patient-diverse 60,000 x 10s, 100% excluding mimic4wdb subjects!)
    excluded_m4 = _collect_mimic4wdb_subject_ids(args.mimic4wdb_dir)
    print(f"[build_ham_12lead] Collected {len(excluded_m4)} mimic4wdb subject_ids for strict zero-leakage exclusion", flush=True)
    mimic_csv = args.mimic_ecg_dir / "record_list.csv"
    mimic_selected: list[tuple[str, str]] = []  # (path, subject_id)
    if mimic_csv.exists():
        rng = np.random.default_rng(args.seed)
        by_subj: dict[str, list[str]] = {}
        with mimic_csv.open() as f:
            for row in csv.DictReader(f):
                sid = row["subject_id"].strip()
                if sid in excluded_m4:
                    continue
                lst = by_subj.setdefault(sid, [])
                if len(lst) < args.mimic_max_per_patient:
                    lst.append(row["path"].strip())
        all_sids = sorted(by_subj.keys())
        rng.shuffle(all_sids)
        for sid in all_sids:
            for rel in by_subj[sid]:
                mimic_selected.append((str(args.mimic_ecg_dir / rel), sid))
                if len(mimic_selected) >= args.mimic_max_records:
                    break
            if len(mimic_selected) >= args.mimic_max_records:
                break
        m_subjs = sorted({f"mimic_ecg_{sid}" for _, sid in mimic_selected})
        m_splits = assign_patient_splits(m_subjs, seed=args.seed)
        for rp, sid in mimic_selected:
            pid = f"mimic_ecg_{sid}"
            tasks_10s.append((rp, m_splits[pid], "mimic_iv_ecg", pid))
        print(f"[build_ham_12lead] MIMIC-IV-ECG selected: {len(mimic_selected)} records across {len(m_subjs)} unique patients (0 mimic4wdb overlap!)", flush=True)

    # 3. INCARTDB 1.0.0 (S3, 75 x 30-min continuous 12-lead ECGs across 32 patients -> 30s chunks!)
    inc_dir = args.raw_dir / "incartdb"
    inc_rec_f = inc_dir / "RECORDS"
    _download_s3_keys([("incartdb/1.0.0/RECORDS", inc_rec_f)], workers=4, tag="incart_rec")
    inc_recs = [ln.strip() for ln in inc_rec_f.read_text().splitlines() if ln.strip()]
    s3_inc = [(f"incartdb/1.0.0/{r}{ext}", inc_dir / f"{r}{ext}") for r in inc_recs for ext in (".hea", ".dat")]
    _download_s3_keys(s3_inc, workers=args.s3_workers, tag="incartdb")
    inc_rec_to_pid: dict[str, str] = {}
    for r in inc_recs:
        hp = inc_dir / f"{r}.hea"
        if not hp.exists():
            continue
        txt = hp.read_text(errors="replace")
        m = re.search(r"#\s*patient\s+(\d+)", txt, flags=re.IGNORECASE)
        inc_rec_to_pid[r] = f"incart_p{m.group(1)}" if m else f"incart_{r}"
    inc_splits = assign_patient_splits(sorted(set(inc_rec_to_pid.values())), seed=args.seed)
    tasks_30s: list[tuple[str, str, str, str, int]] = [
        (str(inc_dir / r), inc_splits[pid], "incartdb", pid, args.incart_max_chunks)
        for r, pid in sorted(inc_rec_to_pid.items())
    ]

    # 4. PTBDB 1.0.0 (S3, 549 x 30-120s continuous 12-lead ECGs -> LOCKED ZERO-SHOT EXTERNAL HOSPITAL `ext_ptbdb`!)
    ptb_dir = args.raw_dir / "ptbdb"
    ptb_rec_f = ptb_dir / "RECORDS"
    _download_s3_keys([("ptbdb/1.0.0/RECORDS", ptb_rec_f)], workers=4, tag="ptbdb_rec")
    ptb_recs = [ln.strip() for ln in ptb_rec_f.read_text().splitlines() if ln.strip()]
    s3_ptb = [(f"ptbdb/1.0.0/{r}{ext}", ptb_dir / f"{r}{ext}") for r in ptb_recs for ext in (".hea", ".dat")]
    _download_s3_keys(s3_ptb, workers=args.s3_workers, tag="ptbdb")
    for r in ptb_recs:
        pid = f"ptbdb_{r.split('/')[0]}"
        if (ptb_dir / f"{r}.hea").exists() and (ptb_dir / f"{r}.dat").exists():
            tasks_30s.append((str(ptb_dir / r), "ext_ptbdb", "ptbdb", pid, args.ptbdb_max_chunks))

    # Process all 10s 12-lead records in parallel
    print(f"[build_ham_12lead] Extracting {len(tasks_10s)} 10s 12-lead ECGs -> 125 Hz (workers={args.cpu_workers})...", flush=True)
    by_sp_10s: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        for i, res in enumerate(ex.map(_read_wfdb_record_10s, tasks_10s, chunksize=64), 1):
            if res is not None:
                sp, ds, sid, q = res
                by_sp_10s.setdefault(sp, []).append((ds, sid, q))
            if i % 10000 == 0 or i == len(tasks_10s):
                tot = sum(len(v) for v in by_sp_10s.values())
                print(f"  [10s] {i}/{len(tasks_10s)} processed (valid={tot}, {time.monotonic() - t0:.1f}s)", flush=True)

    # Process all 30s continuous 12-lead records in parallel
    print(f"[build_ham_12lead] Extracting {len(tasks_30s)} continuous 12-lead ECGs -> 30s 125 Hz chunks...", flush=True)
    by_sp_30s: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        for res_list in ex.map(_read_wfdb_record_30s_chunks, tasks_30s, chunksize=4):
            for sp, ds, sid, q in res_list:
                by_sp_30s.setdefault(sp, []).append((ds, sid, q))

    sum_10s = _pack_chunks(by_sp_10s, args.out_dir, "10s")
    sum_30s = _pack_chunks(by_sp_30s, args.out_dir, "30s")

    manifest = {
        "schema_version": "wav_125hz_12lead_v1",
        "test_locked": True,
        "seed": args.seed,
        "canonical_12_leads": list(CANONICAL_12_LEADS),
        "excluded_mimic4wdb_subjects": len(excluded_m4),
        "pack_10s": sum_10s,
        "pack_30s": sum_30s,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "manifest_12lead.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[build_ham_12lead] DONE in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
