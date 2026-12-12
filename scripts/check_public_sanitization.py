#!/usr/bin/env python3
"""Automated public-repository sanitization gate for `swinus-rhythms`.

Checks tracked/staged files (and optional commit message) to prevent accidental
leaks of hardcoded local/cluster filesystem paths, specific HPC account/partition
names, GPU allocation counts, or private usernames into git history.

If a gitignored `.hpc_local/private_blocklist.txt` exists locally (one case-insensitive
regex per line), those site-specific patterns are checked automatically as well.

Usage:
  python3 scripts/check_public_sanitization.py              # check all git-tracked files
  python3 scripts/check_public_sanitization.py --staged     # check staged files (pre-commit)
  python3 scripts/check_public_sanitization.py --commit-msg-file .git/COMMIT_EDITMSG
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

# Generic public-safe patterns (contain NO site-specific secrets or identifiers)
GENERIC_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "hardcoded_personal_or_cluster_path",
        re.compile(
            r"(?:^|[\s\"'(=:,])/(?:Users|home|blue|orange|red|gpfs|lustre|scratch)/[A-Za-z0-9_.-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "slurm_non_template_account",
        re.compile(r"^#SBATCH\s+--account=(?!YOUR_ACCOUNT\b)\S+", re.MULTILINE),
    ),
    (
        "slurm_non_template_partition",
        re.compile(r"^#SBATCH\s+--partition=(?!YOUR_(?:GPU|CPU)_PARTITION\b)\S+", re.MULTILINE),
    ),
    (
        "slurm_specific_gpu_type_or_multi_gpu",
        re.compile(r"^#SBATCH\s+--gres=gpu:(?!1\b)\S+", re.MULTILINE | re.IGNORECASE),
    ),
    (
        "slurm_active_qos",
        re.compile(r"^#SBATCH\s+--qos=\S+", re.MULTILINE),
    ),
    (
        "gpu_count_or_hardware_allocation",
        re.compile(
            r"\b(?:[1-9]\d*)\s*(?:x\s*)?(?:gpus?|b200s?|rtx\s*6000s?|rtx6000s?|a100s?|h100s?|h200s?|l4s?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "specific_gpu_hardware_model",
        re.compile(
            r"\b(?:b200|rtx\s*pro\s*6000|rtx\s*6000|rtx6000|h100|h200|a100|v100|a10g|l40s?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cluster_compute_hostname",
        re.compile(r"\bc\d{4}[a-z]-s\d+\b"),
    ),
]

BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf",
    ".wasm", ".bin", ".npy", ".npz", ".pt", ".onnx", ".safetensors",
}

SKIP_FILES = {
    "scripts/check_public_sanitization.py",
    "swinus_ham_wasm/Cargo.lock",
}


def _load_private_rules(repo_root: Path) -> list[tuple[str, re.Pattern[str]]]:
    rules: list[tuple[str, re.Pattern[str]]] = []
    bl = repo_root / ".hpc_local" / "private_blocklist.txt"
    if not bl.is_file():
        return rules
    for i, raw in enumerate(bl.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rules.append((f"private_blocklist_L{i}", re.compile(line, re.IGNORECASE)))
    return rules


def _scan_text(label: str, text: str, rules: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    findings: list[str] = []
    lines = text.splitlines()
    for rname, pat in rules:
        for m in pat.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            snippet = lines[line_no - 1].strip() if 0 < line_no <= len(lines) else m.group(0)
            findings.append(f"  [{rname}] {label}:{line_no}: {snippet[:140]}")
            if len(findings) >= 50:
                return findings
    return findings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged", action="store_true", help="Check staged files only")
    ap.add_argument("--all-working", action="store_true", help="Check all non-ignored repo files")
    ap.add_argument("--commit-msg-file", type=Path, default=None)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    rules = GENERIC_RULES + _load_private_rules(repo_root)
    violations: list[str] = []

    if args.commit_msg_file is not None and args.commit_msg_file.is_file():
        msg = args.commit_msg_file.read_text(encoding="utf-8", errors="replace")
        # Ignore comment lines in commit message
        clean_msg = "\n".join(ln for ln in msg.splitlines() if not ln.lstrip().startswith("#"))
        violations.extend(_scan_text("COMMIT_MSG", clean_msg, rules))

    if args.staged:
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
        files = subprocess.check_output(cmd, cwd=repo_root, text=True).splitlines()
    elif args.all_working:
        cmd = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
        files = subprocess.check_output(cmd, cwd=repo_root, text=True).splitlines()
    else:
        cmd = ["git", "ls-files"]
        files = subprocess.check_output(cmd, cwd=repo_root, text=True).splitlines()

    for rel in sorted(set(files)):
        if rel in SKIP_FILES:
            continue
        p = repo_root / rel
        if not p.is_file() or p.suffix.lower() in BINARY_EXTS:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        violations.extend(_scan_text(rel, txt, rules))

    if violations:
        print(f"SANITIZATION FAILED ({len(violations)} finding(s)):", file=sys.stderr)
        for v in violations[:50]:
            print(v, file=sys.stderr)
        return 1

    print(f"SANITIZATION PASSED ({len(files)} file(s) scanned, {len(rules)} rules active).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
