"""Transparent, strictly causal forecasting & clinical event baselines.

Fixes Bug 6 from the Oct 21 pilot (`bounded_trend` used `ptp(yy)/60`, blowing up
on any transient spike to -107.5% skill) by implementing:
1. Persistence (carry last valid value forward).
2. Causal EWMA / Recent Median.
3. Robust Damped Trend: Theil-Sen median pairwise slope on recent valid points,
   tightly rate-clamped + exponentially damped over horizon (`tau * (1 - exp(-h/tau))`).
4. Static Current-MAP Threshold baseline (mandatory forward-cohort comparator per
   Enevoldsen & Vistisen 2022, Davies et al. 2024, Mulder et al. 2024, Florax 2026 RCT).
"""
from __future__ import annotations

import numpy as np


def _theil_sen_slope(t: np.ndarray, y: np.ndarray) -> float:
    """Robust median pairwise slope (immune to single-point arterial flush spikes)."""
    n = len(t)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n - 1):
        dt = t[i + 1 :] - t[i]
        dy = y[i + 1 :] - y[i]
        valid = dt > 0
        if np.any(valid):
            slopes.append(dy[valid] / dt[valid])
    if not slopes:
        return 0.0
    return float(np.median(np.concatenate(slopes)))


def forecast_baselines_1d(
    context: np.ndarray,
    horizon: int = 60,
    recent_window: int = 30,
    damp_tau: float = 25.0,
    ewma_alpha: float = 0.25,
    max_slope_per_step: float = 0.5,
    clip_bounds: tuple[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal 1D baselines from context `(T,)` -> `{name: (H,)}`.

    Only uses finite values inside `context`. Returns NaN array if context has zero
    finite entries.
    """
    x = np.asarray(context, dtype=np.float64)
    idx = np.flatnonzero(np.isfinite(x))
    if len(idx) == 0:
        nan_h = np.full(horizon, np.nan, dtype=np.float32)
        return {
            "persistence": nan_h.copy(),
            "recent_median": nan_h.copy(),
            "causal_ewma": nan_h.copy(),
            "robust_damped_trend": nan_h.copy(),
        }

    last = float(x[idx[-1]])
    rec_idx = idx[idx >= len(x) - recent_window]
    if len(rec_idx) == 0:
        rec_idx = idx[-1:]
    rec_y = x[rec_idx]

    # 1. Persistence
    pers = np.full(horizon, last, dtype=np.float64)

    # 2. Recent median
    med = np.full(horizon, float(np.median(rec_y)), dtype=np.float64)

    # 3. Causal EWMA over valid points in recent window
    ew = float(rec_y[0])
    for v in rec_y[1:]:
        ew = ewma_alpha * float(v) + (1.0 - ewma_alpha) * ew
    ewma_pred = np.full(horizon, ew, dtype=np.float64)

    # 4. Robust Theil-Sen damped trend (immune to spike blowups!)
    slope = _theil_sen_slope(rec_idx.astype(np.float64), rec_y)
    # Clamp slope both by physical ceiling and by robust IQR of recent window
    iqr = float(np.percentile(rec_y, 75) - np.percentile(rec_y, 25)) if len(rec_y) >= 4 else 0.0
    iqr_cap = max(0.05, iqr / max(float(recent_window), 1.0))
    slope = float(np.clip(slope, -min(max_slope_per_step, iqr_cap), min(max_slope_per_step, iqr_cap)))
    steps = np.arange(1, horizon + 1, dtype=np.float64) + float(len(x) - 1 - idx[-1])
    damped_steps = damp_tau * (1.0 - np.exp(-steps / max(damp_tau, 1e-3)))
    trend_pred = ew + slope * damped_steps

    out = {
        "persistence": pers,
        "recent_median": med,
        "causal_ewma": ewma_pred,
        "robust_damped_trend": trend_pred,
    }
    if clip_bounds is not None:
        lo, hi = clip_bounds
        out = {k: np.clip(v, lo, hi) for k, v in out.items()}
    return {k: v.astype(np.float32) for k, v in out.items()}


def forecast_baselines_multivariate(
    context: np.ndarray,
    horizon: int = 60,
    channel_bounds: list[tuple[float, float] | None] | None = None,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Compute baselines for `(V, T)` context -> `{name: (V, H)}`."""
    v = context.shape[0]
    per_ch = [
        forecast_baselines_1d(
            context[j],
            horizon=horizon,
            clip_bounds=channel_bounds[j] if channel_bounds else None,
            **kwargs,
        )
        for j in range(v)
    ]
    names = list(per_ch[0].keys())
    return {name: np.stack([c[name] for c in per_ch], axis=0) for name in names}


def static_current_map_risk(current_map: np.ndarray, threshold: float = 65.0) -> np.ndarray:
    """Static current-MAP hypotension risk score (`-current_map`).

    Higher score = higher risk of impending MAP < threshold.
    Mandatory forward-cohort clinical baseline (Mulder 2024; Florax 2026 RCT).
    """
    return (-np.asarray(current_map, dtype=np.float64)).astype(np.float32)


def persistence_forecast(context: np.ndarray, horizon: int = 60) -> np.ndarray:
    return forecast_baselines_1d(context, horizon=horizon)["persistence"]


def ewma_forecast(context: np.ndarray, horizon: int = 60, halflife: float = 6.0) -> np.ndarray:
    alpha = 1.0 - float(np.exp(-np.log(2.0) / max(halflife, 1e-3)))
    return forecast_baselines_1d(context, horizon=horizon, ewma_alpha=alpha)["causal_ewma"]


def robust_damped_trend_forecast(
    context: np.ndarray, horizon: int = 60, window: int = 30, damping: float = 0.92
) -> np.ndarray:
    damp_tau = -1.0 / float(np.log(np.clip(damping, 0.5, 0.999)))
    return forecast_baselines_1d(context, horizon=horizon, recent_window=window, damp_tau=damp_tau)["robust_damped_trend"]

