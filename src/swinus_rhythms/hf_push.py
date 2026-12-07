"""Push best `swinus-*` single-model checkpoints & metrics to Hugging Face as PRIVATE repos.

Hard guarantees:
- Strictly enforces `private=True` on every created/updated repo and verifies via `api.repo_info`.
- Enforces `swinus-` prefix on every HF repo slug.
- Never uploads raw patient data or waveforms (only model weights, config JSON, metrics JSON, model card).
- Routes all HF Xet/Hub/XDG/tmp caches into `$SLURM_TMPDIR`, `$SWINUS_TMP`, or the system temp directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

_TMP_HF = os.environ.get("SLURM_TMPDIR") or os.environ.get("SWINUS_TMP") or tempfile.gettempdir()
_HF_CACHE = os.path.join(_TMP_HF, "hf_upload_cache")
for _k, _sub in [
    ("HF_XET_CACHE", "xet"),
    ("HF_HUB_CACHE", "hub"),
    ("XDG_CACHE_HOME", "xdg"),
    ("TMPDIR", "tmp"),
]:
    _p = os.path.join(_HF_CACHE, _sub)
    os.makedirs(_p, exist_ok=True)
    os.environ[_k] = _p
# Ensure online mode for push even if training ran with HF_HUB_OFFLINE=1
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

from huggingface_hub import HfApi  # noqa: E402


ALLOWED_EXTS = {".pt", ".safetensors", ".onnx", ".json", ".yaml", ".yml", ".md", ".txt"}


def push_swinus_model(
    run_dir: Path,
    repo_slug: str,
    title: str,
    summary: str,
    owner: str | None = None,
) -> str:
    if not repo_slug.startswith("swinus-"):
        raise ValueError(f"Model repo_slug MUST start with 'swinus-', got {repo_slug!r}")
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        for cand in (
            Path.home() / ".cache" / "huggingface" / "token",
            Path.home() / ".huggingface" / "token",
        ):
            if cand.is_file():
                token = cand.read_text(encoding="utf-8").strip()
                break
    api = HfApi(token=token)
    me = api.whoami()
    ns = owner or me["name"]
    repo_id = f"{ns}/{repo_slug}"

    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if not info.private:
        raise RuntimeError(f"ABORT: repo {repo_id} is NOT private! Refusing to upload.")

    # Collect clean model artifacts (weights, configs, metrics — ZERO raw data!)
    files_to_push: list[Path] = []
    for p in sorted(run_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
            # Skip any giant prediction arrays or raw files
            if p.name.startswith("preds_") or p.stat().st_size > 8 * 1024**3:
                continue
            files_to_push.append(p)
    if not files_to_push:
        raise RuntimeError(f"No uploadable model/config/metric files found in {run_dir}")

    # Load metrics if present to include in private model card
    metrics_md = ""
    for mf in sorted(run_dir.glob("metrics*.json")):
        try:
            data = json.loads(mf.read_text())
            metrics_md += f"\n### `{mf.name}`\n```json\n{json.dumps(data, indent=2)[:4000]}\n```\n"
        except Exception:
            pass

    card = (
        f"---\n"
        f"tags:\n"
        f"  - swinus\n"
        f"  - blood-pressure\n"
        f"  - ecg\n"
        f"  - ppg\n"
        f"  - time-series-forecasting\n"
        f"  - medical-ai\n"
        f"---\n\n"
        f"# {title}\n\n"
        f"**Model ID:** `{repo_slug}` (Private Backup)\n\n"
        f"## Summary\n{summary}\n\n"
        f"## Artifacts\n"
        + "\n".join(f"- `{f.name}` ({f.stat().st_size / 1e6:.2f} MB)" for f in files_to_push)
        + f"\n{metrics_md}\n"
    )

    with tempfile.TemporaryDirectory(dir=_HF_CACHE) as td:
        card_path = Path(td) / "README.md"
        card_path.write_text(card)
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Update {repo_slug} model card",
        )

    for fp in files_to_push:
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=fp.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {fp.name} for {repo_slug}",
        )
        print(f"[hf_push] Uploaded {fp.name} ({fp.stat().st_size / 1e6:.2f} MB) -> {repo_id}", flush=True)

    # Double-check privacy after upload
    info2 = api.repo_info(repo_id=repo_id, repo_type="model")
    assert info2.private, f"Repo {repo_id} privacy verification failed!"
    print(f"[hf_push] VERIFIED PRIVATE: https://huggingface.co/{repo_id}", flush=True)
    return repo_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--repo-slug", type=str, required=True)
    ap.add_argument("--title", type=str, required=True)
    ap.add_argument("--summary", type=str, required=True)
    ap.add_argument("--owner", type=str, default=None)
    args = ap.parse_args()
    push_swinus_model(args.run_dir, args.repo_slug, args.title, args.summary, owner=args.owner)


if __name__ == "__main__":
    main()
