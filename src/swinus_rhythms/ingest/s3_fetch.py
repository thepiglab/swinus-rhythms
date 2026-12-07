"""Fast, resumable, zero-dependency anonymous HTTPS S3 fetcher for `physionet-open`.

Downloads directly from `https://physionet-open.s3.amazonaws.com/` (no AWS credentials
required, avoids physionet.org rate limits), verifies file size before skipping existing
files, writes atomically via `.part` -> final path, and records `DOWNLOAD_MANIFEST.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from swinus_rhythms.ingest.catalog import DATASET_CATALOG, get_dataset_spec

S3_BASE = "https://physionet-open.s3.amazonaws.com/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_s3_objects(prefix: str) -> list[tuple[str, int]]:
    """List all `(key, size_bytes)` under `prefix` via S3 ListObjectsV2."""
    items: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        url = f"{S3_BASE}?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        for attempt in range(5):
            try:
                xml_bytes = urllib.request.urlopen(url, timeout=30).read()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (2 ** attempt))
        root = ET.fromstring(xml_bytes)
        for obj in root.findall("s3:Contents", S3_NS):
            key = obj.findtext("s3:Key", default="", namespaces=S3_NS)
            size = int(obj.findtext("s3:Size", default="0", namespaces=S3_NS))
            if key and not key.endswith("/"):
                items.append((key, size))
        if root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS) == "true":
            token = root.findtext("s3:NextContinuationToken", namespaces=S3_NS)
        else:
            break
    return items


def download_one(
    key: str,
    expected_size: int,
    prefix: str,
    out_dir: Path,
    max_attempts: int = 5,
) -> tuple[str, int, str]:
    """Download one S3 object atomically. Returns `(rel_path, size, status)`."""
    rel = key[len(prefix) :] if key.startswith(prefix) else key
    dst = out_dir / rel
    if dst.exists() and dst.stat().st_size == expected_size:
        return rel, expected_size, "skipped"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + f".part.{os.getpid()}")
    url = S3_BASE + urllib.parse.quote(key, safe="/")
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as f:
                written = 0
                while True:
                    chunk = resp.read(1 << 18)  # 256 KiB
                    if not chunk:
                        break
                    f.write(chunk)
                    written += len(chunk)
            if expected_size > 0 and written != expected_size:
                raise IOError(f"Short read {written} != {expected_size} for {key}")
            part.replace(dst)
            return rel, written, "downloaded"
        except Exception as e:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt == max_attempts - 1:
                return rel, 0, f"error:{e!r}"
            time.sleep(1.5 * (2 ** attempt))
    return rel, 0, "error:exhausted"


def fetch_dataset_s3(
    name: str,
    out_root: Path,
    workers: int = 16,
    max_files: int | None = None,
) -> dict[str, object]:
    spec = get_dataset_spec(name)
    if spec.source_kind != "s3_physionet":
        raise ValueError(f"{name} is not an s3_physionet dataset ({spec.source_kind})")
    t0 = time.monotonic()
    items = list_s3_objects(spec.source_id)
    if max_files is not None:
        items = items[:max_files]
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    total_expected = sum(sz for _, sz in items)
    print(
        f"[s3_fetch] {name} ({spec.license}): {len(items)} files, "
        f"{total_expected / 1e9:.2f} GB -> {out_dir}",
        flush=True,
    )
    downloaded = skipped = errors = 0
    bytes_dl = 0
    err_samples: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(download_one, k, sz, spec.source_id, out_dir)
            for k, sz in items
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rel, nbytes, status = fut.result()
            if status == "downloaded":
                downloaded += 1
                bytes_dl += nbytes
            elif status == "skipped":
                skipped += 1
            else:
                errors += 1
                if len(err_samples) < 20:
                    err_samples.append(f"{rel}: {status}")
            if idx % 200 == 0 or idx == len(items):
                print(
                    f"  [{name}] {idx}/{len(items)} dl={downloaded} skip={skipped} "
                    f"err={errors} ({bytes_dl / 1e9:.2f} GB, {time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    manifest = {
        "name": name,
        "source_id": spec.source_id,
        "license": spec.license,
        "commercial_tier": spec.commercial_tier,
        "leakage_parent": spec.leakage_parent,
        "default_split_role": spec.default_split_role,
        "files_total": len(items),
        "files_downloaded": downloaded,
        "files_skipped": skipped,
        "files_errors": errors,
        "expected_bytes": total_expected,
        "downloaded_bytes": bytes_dl,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "error_samples": err_samples,
    }
    (out_dir / "DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


DEFAULT_S3_FAST_BATCH: tuple[str, ...] = (
    "vitaldb_arrhythmia",
    "rvmh1",
    "prcp",
    "slpdb",
    "senssmarttech",
    "pulse_transit_time_ppg",
    "cerebral_vasoreg_diabetes",
    "cded",
    "mghdb",
    "autonomic_aging",
    "auricle",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_S3_FAST_BATCH))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-files", type=int, default=None)
    args = ap.parse_args()

    summaries = []
    for ds in args.datasets:
        summaries.append(fetch_dataset_s3(ds, args.out_root, workers=args.workers, max_files=args.max_files))
    summary_path = args.out_root / "S3_BATCH_SUMMARY.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n")
    total_err = sum(int(s["files_errors"]) for s in summaries)
    print(f"[s3_fetch] ALL DONE. datasets={len(summaries)} total_errors={total_err}", flush=True)
    if total_err > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
