"""Polite, resumable downloader for open Zenodo, Figshare, Dryad, Mendeley, and
non-S3 PhysioNet HTTP datasets.

Rate-limit hygiene (from HPG_AGENT_GUIDE.md):
- Zenodo: <= 2 concurrent files + gentle pacing (well below Zenodo's 133 req/min IP limit),
  verifies MD5 checksums when provided by Zenodo API.
- Figshare / Dryad / Mendeley: <= 4 concurrent files, MD5/size verified when available.
- PhysioNet HTTP (`physionet.org`): STRICTLY <= 4 concurrent connections with exponential
  backoff on HTTP 429/503 (never triggers cluster-wide rate limits!).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request

from swinus_rhythms.ingest.catalog import get_dataset_spec

UA = "swinus-rhythms-open-data/0.2 (+https://github.com/thepiglab; polite-academic-fetch)"


def _get_json(url: str, timeout: int = 30) -> object:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (2 ** attempt))
    raise RuntimeError(f"Failed to fetch JSON: {url}")


def _download_file(
    url: str,
    dst: Path,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    max_attempts: int = 5,
    timeout: int = 300,
) -> tuple[str, int, str]:
    if dst.exists() and expected_size and dst.stat().st_size == expected_size:
        return dst.name, expected_size, "skipped"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + f".part.{os.getpid()}")
    for attempt in range(max_attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            md5 = hashlib.md5() if expected_md5 else None
            written = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as f:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
                    if md5 is not None:
                        md5.update(chunk)
                    written += len(chunk)
            if expected_size and written != expected_size:
                raise IOError(f"Size mismatch {written} != {expected_size}")
            if md5 is not None and expected_md5:
                clean_md5 = expected_md5.split(":")[-1].strip().lower()
                if md5.hexdigest() != clean_md5:
                    raise IOError(f"MD5 mismatch {md5.hexdigest()} != {clean_md5}")
            part.replace(dst)
            return dst.name, written, "downloaded"
        except Exception as e:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt == max_attempts - 1:
                return dst.name, 0, f"error:{e!r}"
            time.sleep(3.0 * (2 ** attempt))
    return dst.name, 0, "error:exhausted"


def resolve_zenodo(record_id: str) -> list[tuple[str, str, int | None, str | None]]:
    meta = _get_json(f"https://zenodo.org/api/records/{record_id}")
    assert isinstance(meta, dict)
    out = []
    for f in meta.get("files", []):
        key = f["key"]
        url = f["links"]["self"]
        sz = f.get("size")
        csum = f.get("checksum")  # e.g. "md5:..."
        out.append((key, url, int(sz) if sz is not None else None, csum))
    return out


def resolve_figshare(article_id: str) -> list[tuple[str, str, int | None, str | None]]:
    files = _get_json(f"https://api.figshare.com/v2/articles/{article_id}/files?page_size=200")
    assert isinstance(files, list)
    out = []
    for f in files:
        out.append((f["name"], f["download_url"], int(f["size"]), f.get("computed_md5")))
    return out


def resolve_dryad(doi: str) -> list[tuple[str, str, int | None, str | None]]:
    enc = urllib.parse.quote(f"doi:{doi}", safe="")
    meta = _get_json(f"https://datadryad.org/api/v2/datasets/{enc}")
    assert isinstance(meta, dict)
    ver_href = meta["_links"]["stash:version"]["href"]
    files_meta = _get_json(f"https://datadryad.org{ver_href}/files?per_page=100")
    assert isinstance(files_meta, dict)
    out = []
    for f in files_meta.get("_embedded", {}).get("stash:files", []):
        href = f["_links"]["stash:download"]["href"]
        out.append((f["path"], f"https://datadryad.org{href}", int(f.get("size", 0)) or None, None))
    return out


def resolve_mendeley(ds_and_ver: str) -> list[tuple[str, str, int | None, str | None]]:
    ds_id, ver = ds_and_ver.split("/")
    files = _get_json(f"https://data.mendeley.com/public-api/datasets/{ds_id}/files?version={ver}")
    assert isinstance(files, list)
    out = []
    for f in files:
        cd = f.get("content_details", {})
        url = cd.get("download_url")
        if not url:
            continue
        out.append((f["filename"], url, int(cd.get("size", 0)) or None, cd.get("sha256") and None))
    return out


def resolve_physionet_http(slug_ver: str) -> list[tuple[str, str, int | None, str | None]]:
    """Resolve full file list from PhysioNet's `SHA256SUMS.txt` (1 single request!)."""
    base = f"https://physionet.org/files/{slug_ver.rstrip('/')}/"
    req = urllib.request.Request(base + "SHA256SUMS.txt", headers={"User-Agent": UA})
    text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")
    out = []
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            rel = parts[1].lstrip("./")
            if rel and not rel.endswith("/"):
                out.append((rel, base + urllib.parse.quote(rel, safe="/"), None, None))
    return out


def fetch_web_dataset(
    name: str,
    out_root: Path,
    workers: int | None = None,
    max_files: int | None = None,
) -> dict[str, object]:
    spec = get_dataset_spec(name)
    t0 = time.monotonic()
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        if spec.source_kind == "zenodo":
            items = resolve_zenodo(spec.source_id)
            n_workers = min(workers or 2, 2)
        elif spec.source_kind == "figshare":
            items = resolve_figshare(spec.source_id)
            n_workers = min(workers or 4, 4)
        elif spec.source_kind == "dryad":
            items = resolve_dryad(spec.source_id)
            n_workers = min(workers or 2, 2)
        elif spec.source_kind == "mendeley":
            items = resolve_mendeley(spec.source_id)
            n_workers = min(workers or 3, 3)
        elif spec.source_kind == "physionet_http":
            items = resolve_physionet_http(spec.source_id)
            n_workers = min(workers or 4, 4)  # NEVER exceed 4 on physionet.org!
        else:
            raise ValueError(f"Unsupported source_kind={spec.source_kind} for {name}")
    except Exception as e:
        manifest = {"name": name, "source_kind": spec.source_kind, "source_id": spec.source_id, "resolve_error": repr(e)}
        (out_dir / "DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[web_fetch] RESOLVE ERROR {name}: {e!r}", flush=True)
        return manifest

    if max_files is not None:
        items = items[:max_files]
    print(f"[web_fetch] {name} ({spec.source_kind}, {spec.license}): {len(items)} files, workers={n_workers}", flush=True)

    downloaded = skipped = errors = 0
    bytes_dl = 0
    err_samples: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [
            ex.submit(_download_file, url, out_dir / rel, sz, md5)
            for rel, url, sz, md5 in items
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fname, nbytes, status = fut.result()
            if status == "downloaded":
                downloaded += 1
                bytes_dl += nbytes
            elif status == "skipped":
                skipped += 1
            else:
                errors += 1
                if len(err_samples) < 20:
                    err_samples.append(f"{fname}: {status}")
            if idx % 50 == 0 or idx == len(items):
                print(
                    f"  [{name}] {idx}/{len(items)} dl={downloaded} skip={skipped} "
                    f"err={errors} ({bytes_dl / 1e9:.2f} GB, {time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    manifest = {
        "name": name,
        "source_kind": spec.source_kind,
        "source_id": spec.source_id,
        "license": spec.license,
        "commercial_tier": spec.commercial_tier,
        "leakage_parent": spec.leakage_parent,
        "default_split_role": spec.default_split_role,
        "files_total": len(items),
        "files_downloaded": downloaded,
        "files_skipped": skipped,
        "files_errors": errors,
        "downloaded_bytes": bytes_dl,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "error_samples": err_samples,
    }
    (out_dir / "DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


DEFAULT_ZENODO_FIGSHARE_BATCH: tuple[str, ...] = (
    "eurobavar",
    "ppg_bp_guilin",
    "four_wavelength_ppg_bp",
    "dryad_sah_icu",
    "cp_ppg",
    "ans_controlled_breathing",
    "cop_finger_press_bp",
    "cardiowave_portable",
    "periop_ecg_ppg_abg",
    "cm_cad",
    "erlangen_radar_tfm",
    "mendeley_ecg_ppg_exercise_2026",
    "sacr_hypertension_therapy",
)

DEFAULT_PHYSIONET_POLITE_BATCH: tuple[str, ...] = (
    "bp_graphene_bioz",
    "scg_rhc_wearable",
    "cerebral_perfusion_diabetes",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--batch", choices=["zenodo_figshare", "physionet_polite", "custom"], default="zenodo_figshare")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--max-files", type=int, default=None)
    args = ap.parse_args()

    if args.datasets:
        ds_list = args.datasets
    elif args.batch == "zenodo_figshare":
        ds_list = list(DEFAULT_ZENODO_FIGSHARE_BATCH)
    else:
        ds_list = list(DEFAULT_PHYSIONET_POLITE_BATCH)

    summaries = []
    for ds in ds_list:
        summaries.append(fetch_web_dataset(ds, args.out_root, workers=args.workers, max_files=args.max_files))
    out_summary = args.out_root / f"WEB_BATCH_{args.batch.upper()}_SUMMARY.json"
    out_summary.write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"[web_fetch] DONE batch={args.batch} datasets={len(summaries)}", flush=True)


if __name__ == "__main__":
    main()
