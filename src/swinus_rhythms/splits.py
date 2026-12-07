"""Strict patient-level splitting, cross-dataset quantized waveform-fingerprint
deduplication, and single-look `test_locked` evaluation gate.

Enforces strict zero-leakage splitting discipline:
1. NEVER split by window, clip, or surgery `caseid` — ALWAYS group by `patient_id`
   (`subjectid` in VitalDB, `subject_id` in MIMIC, `animal_id` in porcine cohorts).
2. Deduplicate overlapping cohorts (e.g., MIMIC-III Unmatched vs Matched, MIMIC-III
   vs MIMIC-IV BIDMC 2008-2012 overlap) using quantized (0.5 mmHg / 1 bpm) sliding
   window SHA-256 fingerprints across ALL validation/test/external cohorts.
3. Enforce a hard `test_locked=True` gate in evaluation APIs so model architecture,
   hyperparameters, checkpoints, and alarm thresholds are chosen strictly on `val`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Mapping, Sequence

import numpy as np


class TestSplitLockedError(RuntimeError):
    """Raised when attempting to score a locked test/external split before val selection."""


@dataclass(frozen=True)
class EvaluationGate:
    """Hard single-look evaluation lock."""

    test_locked: bool = True
    selected_checkpoint_id: str | None = None
    val_metric_value: float | None = None

    def check_allowed(self, split_name: str) -> None:
        if split_name in ("train", "val", "validation", "calibration"):
            return
        if self.test_locked:
            raise TestSplitLockedError(
                f"Split {split_name!r} is LOCKED (`test_locked=True`). "
                "Select exactly one checkpoint/hyperparameter config on `val` before "
                "unlocking single-look test/external evaluation."
            )
        if not self.selected_checkpoint_id:
            raise TestSplitLockedError(
                f"Cannot unlock {split_name!r} without recording `selected_checkpoint_id`."
            )


def waveform_fingerprints(
    map_series: np.ndarray,
    hr_series: np.ndarray | None = None,
    window_steps: int = 60,
    stride_steps: int = 30,
    min_finite_frac: float = 0.8,
    bp_quantum_mmhg: float = 0.5,
    hr_quantum_bpm: float = 1.0,
) -> set[bytes]:
    """Compute quantized sliding-window SHA-256 digests for cross-dataset leakage checks.

    Uses a 60-min 0.5-mmHg quantized fingerprinting rule, generalized to paired (MAP, HR)
    so identical patient recordings under different IDs (e.g. MIMIC-III unmatched vs
    matched, or BIDMC 2008-2012 MIMIC-III vs MIMIC-IV) are caught deterministically.
    """
    m = np.asarray(map_series, dtype=np.float64)
    n = len(m)
    if n < window_steps:
        return set()
    h = np.asarray(hr_series, dtype=np.float64) if hr_series is not None else None
    if h is not None and len(h) != n:
        raise ValueError(f"MAP length {n} != HR length {len(h)}")

    digests: set[bytes] = set()
    for start in range(0, n - window_steps + 1, stride_steps):
        seg_m = m[start : start + window_steps]
        fin_m = np.isfinite(seg_m)
        if fin_m.mean() < min_finite_frac:
            continue
        # Skip trivial flatlines (identical constant values across unrelated subjects)
        if np.nanstd(seg_m) < bp_quantum_mmhg:
            continue
        qm = np.where(fin_m, np.round(seg_m / bp_quantum_mmhg), -32768).astype(np.int16)
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(b"exact:")
        hasher.update(qm.tobytes())
        if h is not None:
            seg_h = h[start : start + window_steps]
            fin_h = np.isfinite(seg_h)
            if fin_h.mean() >= min_finite_frac:
                qh = np.where(fin_h, np.round(seg_h / hr_quantum_bpm), -32768).astype(np.int16)
                hasher.update(qh.tobytes())
        digests.add(hasher.digest())

        # Also emit coarse 5-step block-median digest (2 mmHg quantum) to catch resampled/re-encoded copies
        if window_steps >= 60 and window_steps % 5 == 0:
            blocks = seg_m.reshape(-1, 5)
            bmed = np.nanmedian(blocks, axis=1)
            if np.all(np.isfinite(bmed)) and np.std(bmed) >= 2.0:
                qc = np.round(bmed / 2.0).astype(np.int16)
                chash = hashlib.blake2b(digest_size=16)
                chash.update(b"coarse:")
                chash.update(qc.tobytes())
                digests.add(chash.digest())
    return digests


def detect_fingerprint_overlaps(
    candidate_records: Mapping[str, set[bytes]],
    protected_fingerprints: set[bytes],
    min_matching_windows: int = 1,
) -> dict[str, int]:
    """Return `{record_id: overlap_count}` for every candidate colliding with protected splits."""
    overlaps: dict[str, int] = {}
    for rec_id, fps in candidate_records.items():
        hits = len(fps & protected_fingerprints)
        if hits >= min_matching_windows:
            overlaps[rec_id] = hits
    return overlaps


def stratified_patient_split(
    records: Sequence[Mapping[str, object]],
    patient_key: str = "patient_id",
    stratify_key: str | None = "has_hypotension",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """Assign every unique patient strictly to ONE of `train`, `val`, `test`.

    Returns `{patient_id: split_name}` and asserts zero patient intersection across splits.
    """
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")

    patient_strata: dict[str, int] = {}
    for rec in records:
        pid = str(rec[patient_key])
        label = int(bool(rec.get(stratify_key, False))) if stratify_key else 0
        # If any stay/surgery of a patient has the positive event, stratify patient as positive
        patient_strata[pid] = max(patient_strata.get(pid, 0), label)

    rng = np.random.default_rng(seed)
    by_stratum: dict[int, list[str]] = {}
    for pid, st in sorted(patient_strata.items()):
        by_stratum.setdefault(st, []).append(pid)

    assignments: dict[str, str] = {}
    for st, pids in sorted(by_stratum.items()):
        order = list(pids)
        rng.shuffle(order)
        n = len(order)
        n_val = int(round(n * val_frac))
        n_test = int(round(n * test_frac))
        if n >= 3:
            n_val = max(1, n_val)
            n_test = max(1, n_test)
        n_train = max(0, n - n_val - n_test)
        for pid in order[:n_train]:
            assignments[pid] = "train"
        for pid in order[n_train : n_train + n_val]:
            assignments[pid] = "val"
        for pid in order[n_train + n_val :]:
            assignments[pid] = "test"

    # Hard zero-leakage invariant
    split_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for pid, sp in assignments.items():
        split_sets[sp].add(pid)
    assert not (split_sets["train"] & split_sets["val"])
    assert not (split_sets["train"] & split_sets["test"])
    assert not (split_sets["val"] & split_sets["test"])
    return assignments


def assign_patient_splits(
    subject_ids: Sequence[str],
    train_frac: float = 0.72,
    val_frac: float = 0.14,
    test_frac: float = 0.14,
    seed: int = 2026,
) -> dict[str, str]:
    """Order-independent deterministic BLAKE2b hash split by `subject_id`.

    Because assignment depends ONLY on `(seed, subject_id)`, adding new patients later
    (e.g., `unified_v1` -> `unified_v2`) NEVER moves an existing `val`/`test` patient into `train`!
    """
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")
    out: dict[str, str] = {}
    for sid in set(str(s) for s in subject_ids):
        h = hashlib.blake2b(f"{seed}:{sid}".encode("utf-8"), digest_size=8).digest()
        u = int.from_bytes(h, "big") / float(1 << 64)
        if u < train_frac:
            out[sid] = "train"
        elif u < train_frac + val_frac:
            out[sid] = "val"
        else:
            out[sid] = "test"
    return out


def assert_disjoint_records(
    train_ids: Iterable[str],
    val_ids: Iterable[str],
    test_ids: Iterable[str],
) -> None:
    """Assert pairwise zero overlap across train/val/test patient or record sets."""
    tr, va, te = set(train_ids), set(val_ids), set(test_ids)
    if (tr & va) or (tr & te) or (va & te):
        raise AssertionError(
            f"Leakage detected! train&val={len(tr & va)}, "
            f"train&test={len(tr & te)}, val&test={len(va & te)}"
        )
