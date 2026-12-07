"""Canonical multi-vital & waveform schema, strictly causal artifact cleaning,
and physically coherent blood-pressure parameterizations.

Design principles grounded in physiological monitoring and clinical
hemodynamic monitoring literature (Gardner 1981; Sun 2006; Zong 2004; Enevoldsen 2022):
1. Apply hard physiological bounds & flush/disconnect guards BEFORE downsampling so
   arterial-line flushes (250-300 mmHg), transducer zeroing (<=0 mmHg), and sensor-off
   zeros (SpO2=0, PR=0) never corrupt bin averages.
2. NEVER high-pass filter arterial blood pressure (DC level IS MAP in mmHg).
3. NEVER use sample-0 cumsum for variance on DC-offset signals (catastrophic float32
   cancellation); use strictly causal rolling/EWMA with safe population floors.
4. Preserve raw physical units (mmHg, bpm) alongside strictly causal local anchor-relative
   deltas (dual_input stem) for cross-hospital and cross-species invariance.
5. Enforce physical pressure ordering SBP > MAP > DBP structurally when desired.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

# Primary forecast targets (predicted jointly with 21-quantile distributions)
TARGET_CHANNELS: tuple[str, ...] = ("MAP", "SBP", "DBP", "HR")

# Full canonical 1 Hz / 10 s / 1 m numeric channel order
BASE_NUMERIC_CHANNELS: tuple[str, ...] = (
    "MAP",       # 0: Invasive arterial MAP (mmHg)
    "SBP",       # 1: Invasive arterial Systolic BP (mmHg)
    "DBP",       # 2: Invasive arterial Diastolic BP (mmHg)
    "HR",        # 3: ECG Heart Rate (bpm)
    "SpO2",      # 4: Pulse oximetry saturation (%)
    "PR",        # 5: Pleth pulse rate (bpm)
    "RESP",      # 6: Respiratory rate (breaths/min)
    "EtCO2",     # 7: End-tidal CO2 (mmHg)
    "Temp",      # 8: Core temperature (C)
    "CVP",       # 9: Central venous pressure (mmHg)
    "NIBP_MAP",  # 10: Intermittent cuff MAP (sparse anchor; NaN between cycles!)
    "NIBP_SBP",  # 11: Intermittent cuff SBP (sparse anchor)
    "NIBP_DBP",  # 12: Intermittent cuff DBP (sparse anchor)
)

# Strictly causal derived physiological & waveform-morphology channels
DERIVED_CHANNELS: tuple[str, ...] = (
    "PP",            # SBP - DBP (pulse pressure, mmHg)
    "SI",            # HR / SBP (shock index, bpm/mmHg)
    "MSI",           # HR / MAP (modified shock index)
    "MAP_d1",        # 1-step causal difference
    "MAP_d5",        # 5-step causal difference
    "HR_d1",         # 1-step causal HR difference
    "MAP_std10",     # 10-step causal rolling std (Welford/centered)
    "HR_std10",      # 10-step causal rolling std
    "NIBP_age_s",    # Seconds since last valid NIBP cuff anchor (log1p-ready)
)

# Strictly causal arterial/PPG/ECG waveform-morphology summary channels (1 Hz / 10 s)
WAVEFORM_MORPH_CHANNELS: tuple[str, ...] = (
    "ABP_dpdt_max",  # Max systolic upstroke slope (mmHg/s)
    "ABP_ppv",       # Respiratory pulse pressure variation (%)
    "ABP_sqi",       # Causal arterial beat Signal Quality Index [0, 1]
    "PPG_amp",       # Pleth perfusion amplitude (normalized p95-p05)
    "PPG_sqi",       # Causal PPG Signal Quality Index [0, 1]
    "ECG_sqi",       # Causal ECG Signal Quality Index [0, 1]
    "PAT_rel_ms",    # Within-session relative ECG-R to PPG/ABP-foot delta (ms)
)

ALL_NUMERIC_CHANNELS: tuple[str, ...] = BASE_NUMERIC_CHANNELS + DERIVED_CHANNELS

# Canonical 125 Hz synchronized waveform storage channels (int16 quantized)
WAVEFORM_125HZ_CHANNELS: tuple[str, ...] = ("ECG_II", "ECG_V5", "PPG", "ABP")
ECG_INT16_SCALE_MV: float = 0.002     # 0.002 mV/unit -> +-65.5 mV range (500 units/mV)
ABP_INT16_SCALE_MMHG: float = 0.01    # 0.01 mmHg/unit -> +-327.67 mmHg range (exact DC preservation!)
PPG_INT16_SCALE_UNIT: float = 1e-4    # Robust-normalized PPG units -> +-3.2767 range
INT16_MISSING: int = -32768           # Reserved sentinel for missing/unobserved waveform samples

# Hard physiological validity bounds (applied BEFORE binning/downsampling)
PHYS_BOUNDS: dict[str, tuple[float, float]] = {
    "MAP": (20.0, 250.0),
    "SBP": (30.0, 300.0),
    "DBP": (10.0, 200.0),
    "HR": (20.0, 250.0),
    "SpO2": (50.0, 100.0),
    "PR": (20.0, 250.0),
    "RESP": (2.0, 80.0),
    "EtCO2": (5.0, 95.0),
    "Temp": (30.0, 43.0),
    "CVP": (-10.0, 50.0),
    "NIBP_MAP": (20.0, 250.0),
    "NIBP_SBP": (30.0, 300.0),
    "NIBP_DBP": (10.0, 200.0),
    "PP": (5.0, 200.0),
}

# Maximum physiologically plausible single-step jump at 1 Hz (guards arterial flush/zeroing spikes)
MAX_STEP_JUMP_1HZ: dict[str, float] = {
    "MAP": 35.0,
    "SBP": 55.0,
    "DBP": 35.0,
    "HR": 45.0,
}

# Canonical quantile grid (21 quantiles matching probabilistic time-series evaluation)
QUANTILE_LEVELS_21: tuple[float, ...] = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.025, 0.975,
)
QUANTILE_LEVELS_19: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 20))


@dataclass(frozen=True)
class CleaningPolicy:
    """Versioned, strictly causal artifact-rejection policy."""

    bounds: Mapping[str, tuple[float, float]] = None  # type: ignore[assignment]
    min_pulse_pressure: float = 5.0
    max_step_jump_1hz: Mapping[str, float] = None  # type: ignore[assignment]
    flatline_run_steps: int = 10  # Mask sustained identical ABP runs (blood draw / stopcock)
    enforce_bp_ordering: bool = True
    cadence_s: float = 1.0

    def __post_init__(self) -> None:
        if self.bounds is None:
            object.__setattr__(self, "bounds", PHYS_BOUNDS)
        if self.max_step_jump_1hz is None:
            object.__setattr__(self, "max_step_jump_1hz", MAX_STEP_JUMP_1HZ)


def mask_causal_flatlines(x: np.ndarray, min_run: int = 10, atol: float = 1e-6) -> np.ndarray:
    """Return boolean mask (True = flatline artifact) using ONLY past observations.

    Once a value stays constant for `min_run` consecutive finite steps, step `t`
    onwards is flagged until a real change occurs. Does NOT retroactively mask the
    earlier `min_run - 1` steps, guaranteeing 100% causal invariance when future
    samples are appended!
    """
    n = len(x)
    flagged = np.zeros(n, dtype=bool)
    if min_run <= 1 or n < min_run:
        return flagged
    run = 0
    prev = np.nan
    for i in range(n):
        v = float(x[i])
        if not np.isfinite(v):
            run = 0
            prev = np.nan
            continue
        if np.isfinite(prev) and abs(v - prev) <= atol:
            run += 1
        else:
            run = 1
        prev = v
        if run >= min_run:
            flagged[i] = True
    return flagged


def mask_causal_step_spikes(x: np.ndarray, max_jump: float, recover_window: int = 5) -> np.ndarray:
    """Strictly causal spike/flush detector.

    Flags `x[t]` if `|x[t] - last_clean| > max_jump`, while allowing genuine regime
    shifts to re-anchor if `recover_window` consecutive finite points stay coherent
    with each other (so a real sudden hemodynamic collapse is never permanently masked!).
    """
    n = len(x)
    flagged = np.zeros(n, dtype=bool)
    last_clean = np.nan
    consec_anom = 0
    prev_anom = np.nan
    for i in range(n):
        v = float(x[i])
        if not np.isfinite(v):
            consec_anom = 0
            prev_anom = np.nan
            continue
        if not np.isfinite(last_clean):
            last_clean = v
            continue
        if abs(v - last_clean) > max_jump:
            # Check whether this is a sustained genuine transition vs transient flush/drop
            if np.isfinite(prev_anom) and abs(v - prev_anom) <= max_jump:
                consec_anom += 1
            else:
                consec_anom = 1
            prev_anom = v
            if consec_anom >= recover_window:
                # Re-anchor to sustained new physiological level
                last_clean = v
                consec_anom = 0
                prev_anom = np.nan
            else:
                flagged[i] = True
        else:
            last_clean = v
            consec_anom = 0
            prev_anom = np.nan
    return flagged


def clean_multivariate_vitals(
    data: np.ndarray,
    channel_names: tuple[str, ...] | list[str] = BASE_NUMERIC_CHANNELS,
    policy: CleaningPolicy | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply strictly causal physiological cleaning to `(T, C)` numeric vitals.

    Returns:
        cleaned: `(T, C)` float32 array with invalid/artifact entries set to `np.nan`.
        artifact_mask: `(T, C)` bool array (`True` where a finite raw value was rejected).
    """
    if policy is None:
        policy = CleaningPolicy()
    arr = np.asarray(data, dtype=np.float64).copy()
    if arr.ndim != 2 or arr.shape[1] != len(channel_names):
        raise ValueError(f"Expected shape (T, {len(channel_names)}), got {arr.shape}")

    name_to_idx = {name: i for i, name in enumerate(channel_names)}
    raw_finite = np.isfinite(arr)

    # 1. Hard physiological bounds (also catches nonfinite & sensor-off zeros like SpO2=0, PR=0, MAP<0)
    for name, idx in name_to_idx.items():
        if name in policy.bounds:
            lo, hi = policy.bounds[name]
            bad = np.isfinite(arr[:, idx]) & ((arr[:, idx] < lo) | (arr[:, idx] > hi))
            arr[bad, idx] = np.nan

    # 2. Enforce physical arterial BP ordering (SBP > MAP > DBP and PP >= min_pulse_pressure)
    if policy.enforce_bp_ordering:
        for sys_k, map_k, dia_k in [("SBP", "MAP", "DBP"), ("NIBP_SBP", "NIBP_MAP", "NIBP_DBP")]:
            if sys_k in name_to_idx and dia_k in name_to_idx:
                si, di = name_to_idx[sys_k], name_to_idx[dia_k]
                both = np.isfinite(arr[:, si]) & np.isfinite(arr[:, di])
                bad_pp = both & ((arr[:, si] - arr[:, di]) < policy.min_pulse_pressure)
                arr[bad_pp, si] = np.nan
                arr[bad_pp, di] = np.nan
                if map_k in name_to_idx:
                    mi = name_to_idx[map_k]
                    arr[bad_pp, mi] = np.nan
                    all3 = np.isfinite(arr[:, si]) & np.isfinite(arr[:, mi]) & np.isfinite(arr[:, di])
                    bad_ord = all3 & ((arr[:, mi] <= arr[:, di]) | (arr[:, mi] >= arr[:, si]))
                    arr[bad_ord, si] = np.nan
                    arr[bad_ord, mi] = np.nan
                    arr[bad_ord, di] = np.nan

    # 3. Causal step-spike guard (scaled gently for coarser cadences)
    cadence_scale = max(1.0, np.sqrt(max(policy.cadence_s, 1.0)))
    for name, base_jump in policy.max_step_jump_1hz.items():
        if name in name_to_idx:
            idx = name_to_idx[name]
            spikes = mask_causal_step_spikes(arr[:, idx], max_jump=base_jump * cadence_scale)
            arr[spikes, idx] = np.nan

    # 4. Causal flatline guard on continuous arterial pressures (never on intermittent NIBP!)
    if policy.flatline_run_steps > 1:
        for name in ("MAP", "SBP", "DBP"):
            if name in name_to_idx:
                idx = name_to_idx[name]
                flat = mask_causal_flatlines(arr[:, idx], min_run=policy.flatline_run_steps)
                arr[flat, idx] = np.nan

    artifact_mask = raw_finite & ~np.isfinite(arr)
    return arr.astype(np.float32), artifact_mask


def causal_rolling_std(x: np.ndarray, window: int = 10) -> np.ndarray:
    """Numerically stable strictly causal rolling std (avoids sample-0 cumsum cancellation!)."""
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float32)
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = x[lo : i + 1]
        fin = seg[np.isfinite(seg)]
        if len(fin) >= 2:
            out[i] = float(np.std(fin, dtype=np.float64))
    return out


def compute_causal_derived_features(
    base: np.ndarray,
    cadence_s: float = 1.0,
) -> np.ndarray:
    """Compute strictly causal derived hemodynamic channels from cleaned BASE_NUMERIC_CHANNELS.

    Input `base`: `(T, len(BASE_NUMERIC_CHANNELS))` float32 array.
    Returns `(T, len(DERIVED_CHANNELS))` float32 array.
    """
    t = base.shape[0]
    idx = {k: i for i, k in enumerate(BASE_NUMERIC_CHANNELS)}
    m = base[:, idx["MAP"]].astype(np.float64)
    s = base[:, idx["SBP"]].astype(np.float64)
    d = base[:, idx["DBP"]].astype(np.float64)
    hr = base[:, idx["HR"]].astype(np.float64)
    nibp_m = base[:, idx["NIBP_MAP"]].astype(np.float64)

    pp = np.where(np.isfinite(s) & np.isfinite(d), s - d, np.nan)
    si = np.where(np.isfinite(hr) & np.isfinite(s) & (s > 10.0), hr / s, np.nan)
    msi = np.where(np.isfinite(hr) & np.isfinite(m) & (m > 10.0), hr / m, np.nan)

    map_d1 = np.full(t, np.nan, dtype=np.float64)
    if t > 1:
        map_d1[1:] = m[1:] - m[:-1]
    map_d5 = np.full(t, np.nan, dtype=np.float64)
    if t > 5:
        map_d5[5:] = m[5:] - m[:-5]
    hr_d1 = np.full(t, np.nan, dtype=np.float64)
    if t > 1:
        hr_d1[1:] = hr[1:] - hr[:-1]

    map_std10 = causal_rolling_std(m, window=10)
    hr_std10 = causal_rolling_std(hr, window=10)

    # Strictly causal time since last valid NIBP cuff anchor
    nibp_age = np.full(t, np.nan, dtype=np.float64)
    last_nibp_i = -1
    for i in range(t):
        if np.isfinite(nibp_m[i]):
            last_nibp_i = i
        if last_nibp_i >= 0:
            nibp_age[i] = (i - last_nibp_i) * cadence_s

    return np.stack(
        [pp, si, msi, map_d1, map_d5, hr_d1, map_std10, hr_std10, nibp_age],
        axis=-1,
    ).astype(np.float32)


def decompose_bp_coherent(
    map_val: np.ndarray,
    sbp_val: np.ndarray,
    dbp_val: np.ndarray,
    eps: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map (MAP, SBP, DBP) -> unconstrained coherent coordinates (MAP, log(SBP-MAP), log(MAP-DBP)).

    Guarantees reconstructed SBP > MAP > DBP identically for all finite predictions.
    """
    up = np.maximum(np.asarray(sbp_val, dtype=np.float64) - np.asarray(map_val, dtype=np.float64), eps)
    dn = np.maximum(np.asarray(map_val, dtype=np.float64) - np.asarray(dbp_val, dtype=np.float64), eps)
    return (
        np.asarray(map_val, dtype=np.float32),
        np.log(up).astype(np.float32),
        np.log(dn).astype(np.float32),
    )


def reconstruct_bp_coherent(
    map_val: np.ndarray,
    log_up: np.ndarray,
    log_dn: np.ndarray,
    max_spread: float = 200.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of `decompose_bp_coherent`: guaranteed SBP > MAP > DBP."""
    m = np.asarray(map_val, dtype=np.float64)
    up = np.clip(np.exp(np.clip(log_up, -6.0, 6.0)), 1e-3, max_spread)
    dn = np.clip(np.exp(np.clip(log_dn, -6.0, 6.0)), 1e-3, max_spread)
    return m.astype(np.float32), (m + up).astype(np.float32), (m - dn).astype(np.float32)
