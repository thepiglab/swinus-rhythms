"""Burst-CPU `$SLURM_TMPDIR` streaming extractor for 20 causal intervention, anesthesia,
ventilator, neuro-sedation, and advanced hemodynamic covariate tracks (`CAUSAL_20_CHANNELS`)
from open `CC BY 4.0` VitalDB (6,388 OR cases) and Barcelona SICU (4,349 ICU cases).

Zero raw `.vital` bloat on shared storage: downloads each `.vital` into node-local `$SLURM_TMPDIR`,
reads ONLY 1 Hz numeric/pump/ventilator/hemodynamic tracks (no 500 Hz waveform decoding, so a
32-shard CPU array finishes all 10,700+ cases in ~10 minutes!), writes compact compressed
`causal_1hz/<case_id>.npz` (`causal_1hz: [T, 20]` float32 + `vpc_1hz: [T]` float32), and deletes
the temporary `.vital` file immediately.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.parse
import urllib.request

import numpy as np

from swinus_rhythms.ingest.s3_fetch import S3_BASE
from swinus_rhythms.ingest.stream_vital import find_track

CAUSAL_20_CHANNELS: tuple[str, ...] = (
    "DRUG_PROPOFOL_RATE",   # 0:  mL/h (Orchestra/PPF20_RATE)
    "DRUG_PROPOFOL_CT",     # 1:  ug/mL TCI Target (PPF20_CT, fallback PPF20_CE)
    "DRUG_REMI_RATE",       # 2:  mL/h (RFTN20_RATE / RFTN50_RATE)
    "DRUG_REMI_CT",         # 3:  ng/mL TCI Target (RFTN20_CT / RFTN50_CT, fallback CE)
    "ANES_MAC",             # 4:  Minimum Alveolar Concentration (Primus/MAC)
    "ANES_INSP_AGENT",      # 5:  Inspired volatile MAC-equiv % (INSP_SEVO, INSP_DES/3, INSP_ISO*1.7)
    "ANES_EXP_AGENT",       # 6:  Expired volatile MAC-equiv % (EXP_SEVO, EXP_DES/3, EXP_ISO*1.7)
    "DRUG_VASOPRESSOR",     # 7:  Sum of active pressor rates (NEPI + PHEN + EPH + EPI)
    "DRUG_VASODILATOR",     # 8:  Sum of vasodilator rates (PGE1 + NTG + SNP)
    "DRUG_ROC_RATE",        # 9:  Rocuronium neuromuscular blocker rate (induction/intubation marker)
    "BIS",                  # 10: Bispectral Index sedation depth (0..100)
    "BIS_SR",               # 11: EEG Burst Suppression Ratio (0..100%)
    "VENT_PEEP",            # 12: Positive End-Expiratory Pressure (cmH2O / mbar)
    "VENT_PIP",             # 13: Peak Inspiratory Pressure (cmH2O / mbar)
    "VENT_TV",              # 14: Tidal Volume (mL)
    "VENT_FIO2",            # 15: Inspired Oxygen Fraction (%)
    "CO_LMIN",              # 16: Cardiac Output (L/min)
    "SVV_PCT",              # 17: Stroke Volume Variation / Monitor PPV (%)
    "PLETH_PERF_INDEX",     # 18: Peripheral Perfusion Index (PLETH_PERF_REL)
    "ICP_MEAN",             # 19: Intracranial Pressure mean (mmHg)
)

# Physical bounds (lo, hi) for outlier/disconnect rejection
CAUSAL_BOUNDS: dict[str, tuple[float, float]] = {
    "DRUG_PROPOFOL_RATE": (0.0, 400.0),
    "DRUG_PROPOFOL_CT": (0.0, 25.0),
    "DRUG_REMI_RATE": (0.0, 400.0),
    "DRUG_REMI_CT": (0.0, 40.0),
    "ANES_MAC": (0.0, 6.0),
    "ANES_INSP_AGENT": (0.0, 10.0),
    "ANES_EXP_AGENT": (0.0, 10.0),
    "DRUG_VASOPRESSOR": (0.0, 500.0),
    "DRUG_VASODILATOR": (0.0, 500.0),
    "DRUG_ROC_RATE": (0.0, 200.0),
    "BIS": (0.0, 100.0),
    "BIS_SR": (0.0, 100.0),
    "VENT_PEEP": (0.0, 40.0),
    "VENT_PIP": (0.0, 90.0),
    "VENT_TV": (0.0, 2500.0),
    "VENT_FIO2": (18.0, 100.0),
    "CO_LMIN": (0.5, 25.0),
    "SVV_PCT": (0.0, 80.0),
    "PLETH_PERF_INDEX": (0.0, 50.0),
    "ICP_MEAN": (-15.0, 120.0),
}

SINGLE_TRACK_CANDIDATES: dict[str, tuple[str, ...]] = {
    "DRUG_PROPOFOL_RATE": ("orchestra/ppf20_rate", "ppf20_rate", "ppf_rate", "propofol_rate"),
    "DRUG_PROPOFOL_CT": ("orchestra/ppf20_ct", "ppf20_ct", "orchestra/ppf20_ce", "ppf20_ce"),
    "DRUG_REMI_RATE": ("orchestra/rftn20_rate", "rftn20_rate", "orchestra/rftn50_rate", "rftn50_rate", "remi_rate"),
    "DRUG_REMI_CT": ("orchestra/rftn20_ct", "rftn20_ct", "orchestra/rftn50_ct", "rftn50_ct", "orchestra/rftn20_ce", "rftn20_ce", "orchestra/rftn50_ce", "rftn50_ce"),
    "ANES_MAC": ("primus/mac", "mac"),
    "DRUG_ROC_RATE": ("orchestra/roc_rate", "roc_rate"),
    "BIS": ("bis/bis", "eeg_bis", "bis"),
    "BIS_SR": ("bis/sr", "eeg_ratio_supprn", "bis_sr"),
    "VENT_PEEP": ("primus/peep_mbar", "peep_cmh2o", "solar8000/vent_meas_peep", "peep_mbar", "vent_meas_peep", "primus/set_inter_peep"),
    "VENT_PIP": ("primus/pip_mbar", "pip_cmh2o", "solar8000/vent_pip", "pip_mbar", "vent_pip", "primus/pplat_mbar", "pplat_cmh2o"),
    "VENT_TV": ("primus/tv", "tv_exp", "tv_insp", "primus/set_tv_l"),
    "VENT_FIO2": ("primus/fio2", "solar8000/fio2", "fio2", "primus/set_fio2"),
    "CO_LMIN": ("ev1000/co", "vigileo/co", "vigilance/co", "co_cts", "co"),
    "SVV_PCT": ("ev1000/svv", "vigileo/svv", "ppv"),
    "PLETH_PERF_INDEX": ("pleth_perf_rel", "perf_rel"),
    "ICP_MEAN": ("icp_mean",),
}

VASOPRESSOR_CANDIDATES: tuple[str, ...] = (
    "orchestra/nepi_rate", "nepi_rate",
    "orchestra/phen_rate", "phen_rate",
    "orchestra/eph_rate", "eph_rate",
    "orchestra/epi_rate", "epi_rate",
    "orchestra/dopa_rate", "dopa_rate",
    "orchestra/dobu_rate", "dobu_rate",
)

VASODILATOR_CANDIDATES: tuple[str, ...] = (
    "orchestra/pge1_rate", "pge1_rate",
    "orchestra/ntg_rate", "ntg_rate",
    "orchestra/snp_rate", "snp_rate",
)


def _read_1hz(vf, trk: str, dur_s: int, lo: float, hi: float) -> np.ndarray | None:
    vals = vf.to_numpy(trk, interval=1.0)
    if vals is None or len(vals) == 0:
        return None
    v1 = np.asarray(vals, dtype=np.float64).reshape(-1)
    out = np.full(dur_s, np.nan, dtype=np.float32)
    k = min(dur_s, len(v1))
    seg = v1[:k]
    ok = np.isfinite(seg) & (seg >= lo) & (seg <= hi)
    if not np.any(ok):
        return None
    out[:k] = np.where(ok, seg, np.nan).astype(np.float32)
    return out


def _download_vital(s3_key: str, dst: Path, retries: int = 3) -> None:
    url = f"{S3_BASE.rstrip('/')}/{urllib.parse.quote(s3_key.lstrip('/'), safe='/')}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "swinus-rhythms/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, dst.open("wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed S3 download {s3_key}: {last_err}")


def process_one_case(
    s3_key: str,
    out_root: Path,
    tmp_root: Path,
    overwrite: bool = False,
) -> dict[str, object]:
    import vitaldb

    stem = Path(s3_key).stem
    meta_path = out_root / "meta" / f"{stem}.json"
    num_path = out_root / "num_1hz" / f"{stem}.npz"
    out_dir = out_root / "causal_1hz"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.npz"

    if out_path.exists() and not overwrite:
        return {"case_id": stem, "status": "skip_exists"}
    if not num_path.exists() or not meta_path.exists():
        return {"case_id": stem, "status": "skip_no_base"}

    meta = json.loads(meta_path.read_text())
    dur_s = int(meta.get("dur_s", 0))
    if dur_s < 60:
        return {"case_id": stem, "status": "too_short"}

    local_vital = tmp_root / f"{stem}_{os.getpid()}.vital"
    try:
        _download_vital(s3_key, local_vital)
        vf = vitaldb.VitalFile(str(local_vital))
        tracks = list(vf.get_track_names())

        arr = np.full((dur_s, len(CAUSAL_20_CHANNELS)), np.nan, dtype=np.float32)
        matched: dict[str, str] = {}

        # 1. Single-track direct channels
        for ci, ch in enumerate(CAUSAL_20_CHANNELS):
            if ch not in SINGLE_TRACK_CANDIDATES:
                continue
            trk = find_track(tracks, SINGLE_TRACK_CANDIDATES[ch], allow_substring=False)
            if trk is None:
                continue
            lo, hi = CAUSAL_BOUNDS[ch]
            v = _read_1hz(vf, trk, dur_s, lo, hi)
            if v is not None:
                # Normalize Tidal Volume if stored in Liters (e.g. SET_TV_L ~ 0.5 -> 500 mL)
                if ch == "VENT_TV" and float(np.nanmedian(v)) < 5.0:
                    v = v * 1000.0
                arr[:, ci] = v
                matched[ch] = trk

        # 2. Inspired & Expired volatile anesthetic (unified Sevo-equivalent %)
        for ci, ch, cand_scales in [
            (5, "ANES_INSP_AGENT", [("primus/insp_sevo", 1.0), ("insp_sevo", 1.0), ("primus/insp_des", 1.0 / 3.0), ("insp_des", 1.0 / 3.0), ("primus/insp_iso", 1.7), ("insp_iso", 1.7)]),
            (6, "ANES_EXP_AGENT", [("primus/exp_sevo", 1.0), ("exp_sevo", 1.0), ("primus/exp_des", 1.0 / 3.0), ("exp_des", 1.0 / 3.0), ("primus/exp_iso", 1.7), ("exp_iso", 1.7)]),
        ]:
            lo, hi = CAUSAL_BOUNDS[ch]
            acc = np.full(dur_s, np.nan, dtype=np.float32)
            used_t = []
            seen_t = set()
            for cand, sc in cand_scales:
                trk = find_track(tracks, (cand,), exclude=seen_t, allow_substring=False)
                if trk is None:
                    continue
                seen_t.add(trk)
                v = _read_1hz(vf, trk, dur_s, 0.0, 25.0)
                if v is not None:
                    vs = np.clip(v * sc, lo, hi)
                    acc = np.where(np.isfinite(acc), np.where(np.isfinite(vs), np.maximum(acc, vs), acc), vs)
                    used_t.append(trk)
            if used_t:
                arr[:, ci] = acc
                matched[ch] = "+".join(used_t)

        # 3. Vasopressor & Vasodilator composite infusion rates
        for ci, ch, cands in [
            (7, "DRUG_VASOPRESSOR", VASOPRESSOR_CANDIDATES),
            (8, "DRUG_VASODILATOR", VASODILATOR_CANDIDATES),
        ]:
            lo, hi = CAUSAL_BOUNDS[ch]
            acc = np.zeros(dur_s, dtype=np.float32)
            any_fin = np.zeros(dur_s, dtype=bool)
            used_t = []
            seen_t = set()
            for cand in cands:
                trk = find_track(tracks, (cand,), exclude=seen_t, allow_substring=False)
                if trk is None:
                    continue
                seen_t.add(trk)
                v = _read_1hz(vf, trk, dur_s, lo, hi)
                if v is not None:
                    fin = np.isfinite(v)
                    acc[fin] += v[fin]
                    any_fin |= fin
                    used_t.append(trk)
            if used_t:
                arr[:, ci] = np.where(any_fin, np.clip(acc, lo, hi), np.nan)
                matched[ch] = "+".join(used_t)

        # 4. Bonus Barcelona PVC ectopy track (ECG_VPC_CNT)
        save_dict: dict[str, np.ndarray] = {"causal_1hz": arr}
        vpc_trk = find_track(tracks, ("ecg_vpc_cnt",), allow_substring=False)
        if vpc_trk is not None:
            vv = _read_1hz(vf, vpc_trk, dur_s, 0.0, 300.0)
            if vv is not None:
                save_dict["vpc_1hz"] = vv
                matched["ECG_VPC_CNT"] = vpc_trk

        tmp_npz = out_path.with_name(out_path.name + f".tmp.{os.getpid()}.npz")
        np.savez_compressed(tmp_npz, **save_dict)
        tmp_npz.replace(out_path)
        return {"case_id": stem, "status": "ok", "n_tracks": len(matched), "tracks": list(matched.keys())}
    except Exception as e:
        return {"case_id": stem, "status": f"error:{e!r}"}
    finally:
        try:
            if local_vital.exists():
                local_vital.unlink()
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("vitaldb", "barcelona"), required=True)
    ap.add_argument("--store-root", type=Path, required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    keys_p = args.store_root / f"s3_vital_keys_{args.dataset}.json"
    keys: list[str] = json.loads(keys_p.read_text())
    mine = [k for i, k in enumerate(keys) if (i % args.num_shards) == args.shard_id]

    tmp_base = Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()) / f"swinus_causal_{args.dataset}_{args.shard_id}"
    tmp_base.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    ok = skip = err = 0
    for idx, k in enumerate(mine, 1):
        res = process_one_case(k, args.store_root, tmp_base, overwrite=args.overwrite)
        st = str(res["status"])
        if st == "ok":
            ok += 1
        elif st.startswith("skip"):
            skip += 1
        else:
            err += 1
        if idx % 25 == 0 or idx == len(mine):
            print(
                f"[causal-{args.dataset} shard {args.shard_id}/{args.num_shards}] {idx}/{len(mine)} ok={ok} skip={skip} err={err} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
