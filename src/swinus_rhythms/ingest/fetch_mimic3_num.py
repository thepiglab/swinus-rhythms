"""Strictly polite (<=4 persistent HTTPS keepalive connections) downloader for
MIMIC-III Waveform Database Matched & Unmatched 1 Hz / 1-min HR+ABP numerics.

Reuses existing pre-scanned manifests (`m3_matched_numerics_scan.jsonl` &
`m3_unmatched_numerics_scan.jsonl`) so ZERO header re-scanning requests hit physionet.org.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import ssl
import threading
import time

_TLS = threading.local()
_LOCK = threading.Lock()
_BACKOFF_UNTIL = 0.0


def _get_conn() -> http.client.HTTPSConnection:
    conn = getattr(_TLS, "conn", None)
    if conn is None:
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection("physionet.org", 443, timeout=30, context=ctx)
        _TLS.conn = conn
    return conn


def _reset_conn() -> None:
    conn = getattr(_TLS, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _TLS.conn = None


def polite_get(base_path: str, rel_path: str, max_attempts: int = 6) -> bytes | None:
    global _BACKOFF_UNTIL
    full_path = base_path.rstrip("/") + "/" + rel_path.lstrip("/")
    for attempt in range(max_attempts):
        now = time.monotonic()
        with _LOCK:
            wait = _BACKOFF_UNTIL - now
        if wait > 0:
            time.sleep(wait)
        try:
            conn = _get_conn()
            conn.request(
                "GET",
                full_path,
                headers={
                    "User-Agent": "swinus-rhythms-polite-fetch/0.2",
                    "Connection": "keep-alive",
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return body
            if resp.status == 404:
                return None
            if resp.status in (429, 502, 503, 504):
                delay = min(60.0, 3.0 * (2 ** attempt))
                with _LOCK:
                    _BACKOFF_UNTIL = max(_BACKOFF_UNTIL, time.monotonic() + delay)
                _reset_conn()
                continue
            _reset_conn()
        except Exception:
            _reset_conn()
            time.sleep(min(30.0, 2.0 * (2 ** attempt)))
    return None


def filter_manifest(
    manifest_jsonl: Path,
    mode: str = "1hz",
    min_duration_h: float = 0.5,
    exclude_record_ids: set[str] | None = None,
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    with manifest_jsonl.open() as f:
        for line in f:
            r = json.loads(line)
            sigs = [str(s).upper() for s in r.get("signals", [])]
            has_hr = any(s in ("HR", "PULSE") for s in sigs)
            has_abp = any("ABP" in s or "ART" in s for s in sigs)
            dur = float(r.get("duration_h", 0.0) or 0.0)
            fs = float(r.get("fs", 0.0) or 0.0)
            if not (has_hr and has_abp and dur >= min_duration_h):
                continue
            if mode == "1hz" and fs < 0.5:
                continue
            if mode == "1m" and fs >= 0.5:
                continue
            rec_id = str(r.get("rec_id") or Path(str(r["record"])).name)
            if exclude_record_ids and rec_id in exclude_record_ids:
                continue
            selected.append(r)
    return selected


def download_record(rec: dict[str, object], base_path: str, out_dir: Path) -> tuple[str, int, str]:
    rel_rec = str(rec["record"])  # e.g. p00/p000020/p000020-2183-04-28-17-47n
    parent = str(Path(rel_rec).parent)
    hea_rel = rel_rec + ".hea"
    dat_files = list(rec.get("dat_files") or [Path(rel_rec).name + ".dat"])
    rel_files = [hea_rel] + [f"{parent}/{df}" for df in dat_files]

    all_present = all((out_dir / rf).exists() and (out_dir / rf).stat().st_size > 0 for rf in rel_files)
    if all_present:
        return rel_rec, sum((out_dir / rf).stat().st_size for rf in rel_files), "skipped"

    total_bytes = 0
    for rf in rel_files:
        dst = out_dir / rf
        if dst.exists() and dst.stat().st_size > 0:
            total_bytes += dst.stat().st_size
            continue
        data = polite_get(base_path, rf)
        if data is None:
            return rel_rec, total_bytes, f"missing:{rf}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + f".part.{os.getpid()}")
        part.write_bytes(data)
        part.replace(dst)
        total_bytes += len(data)
    return rel_rec, total_bytes, "downloaded"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--base-path", type=str, required=True, help="/files/mimic3wdb-matched/1.0/ or /files/mimic3wdb/1.0/")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["1hz", "1m", "all"], default="1hz")
    ap.add_argument("--min-duration-h", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4, help="STRICTLY capped at <=4 for physionet.org!")
    ap.add_argument("--exclude-matched-list", type=Path, default=None)
    ap.add_argument("--max-records", type=int, default=None)
    args = ap.parse_args()

    workers = min(max(args.workers, 1), 4)  # Hard safety cap for physionet.org!
    exclude_ids: set[str] | None = None
    if args.exclude_matched_list and args.exclude_matched_list.exists():
        exclude_ids = {
            Path(line.strip()).name.rstrip("n")
            for line in args.exclude_matched_list.read_text().splitlines()
            if line.strip()
        }

    recs = filter_manifest(args.manifest, mode=args.mode, min_duration_h=args.min_duration_h, exclude_record_ids=exclude_ids)
    if args.max_records is not None:
        recs = recs[: args.max_records]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[mimic3_num] base={args.base_path} mode={args.mode} selected={len(recs)} "
        f"workers={workers} -> {args.out_dir}",
        flush=True,
    )

    t0 = time.monotonic()
    dl = skip = err = 0
    bytes_tot = 0
    err_samples: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_record, r, args.base_path, args.out_dir) for r in recs]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec_name, nb, status = fut.result()
            if status == "downloaded":
                dl += 1
                bytes_tot += nb
            elif status == "skipped":
                skip += 1
            else:
                err += 1
                if len(err_samples) < 30:
                    err_samples.append(f"{rec_name}: {status}")
            if idx % 100 == 0 or idx == len(recs):
                print(
                    f"  [mimic3_num] {idx}/{len(recs)} dl={dl} skip={skip} err={err} "
                    f"({bytes_tot / 1e9:.2f} GB, {time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    summary = {
        "manifest": str(args.manifest),
        "base_path": args.base_path,
        "mode": args.mode,
        "selected_records": len(recs),
        "downloaded": dl,
        "skipped": skip,
        "errors": err,
        "downloaded_bytes": bytes_tot,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "error_samples": err_samples,
    }
    (args.out_dir / f"DOWNLOAD_SUMMARY_{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[mimic3_num] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
