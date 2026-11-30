"""Finite-sample split-conformal residual quantiles and cohort diagnostics."""
import math
from dataclasses import dataclass

import numpy as np


def quantile_radius(residuals, alpha: float) -> float:
    """Return the finite-sample corrected absolute-residual quantile.

    If requested coverage cannot be guaranteed with the calibration size, infinity is
    the mathematically conservative radius, rather than an uncorrected max residual.
    """
    values = np.asarray(residuals, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("residuals must be a nonempty finite 1-D array")
    if np.any(values < 0) or not 0 < alpha < 1:
        raise ValueError("residuals must be nonnegative and alpha must be between 0 and 1")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float("inf") if rank > len(values) else float(np.partition(values, rank - 1)[rank - 1])


@dataclass(frozen=True)
class Calibration:
    alpha: float
    pooled_radius: float
    cohort_radii: dict[str, float]
    cohort_sizes: dict[str, int]


def calibrate(y_true, y_pred, groups, alpha=0.1, min_group_size=30) -> Calibration:
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    group = np.asarray(groups, dtype=str)
    if y.ndim != 1 or pred.ndim != 1 or group.ndim != 1 or not (len(y) == len(pred) == len(group)):
        raise ValueError("y, predictions and groups must be equally sized 1-D arrays")
    if len(y) == 0 or not np.all(np.isfinite(y)) or not np.all(np.isfinite(pred)):
        raise ValueError("inputs must be nonempty and finite")
    if min_group_size < 1:
        raise ValueError("minimum group size must be positive")
    residual = np.abs(y - pred)
    pooled = quantile_radius(residual, alpha)
    sizes = {str(g): int(np.sum(group == g)) for g in np.unique(group)}
    radii = {g: quantile_radius(residual[group == g], alpha)
             for g, size in sizes.items() if size >= min_group_size}
    return Calibration(alpha, pooled, radii, sizes)


def intervals(predictions, groups, calibration: Calibration, mode: str):
    pred = np.asarray(predictions, dtype=float)
    group = np.asarray(groups, dtype=str)
    if pred.ndim != 1 or group.ndim != 1 or len(pred) != len(group):
        raise ValueError("predictions and groups must be equally sized 1-D arrays")
    if not np.all(np.isfinite(pred)) or mode not in {"pooled", "cohort"}:
        raise ValueError("invalid predictions or interval mode")
    radii = np.array([calibration.cohort_radii.get(g, calibration.pooled_radius)
                      if mode == "cohort" else calibration.pooled_radius for g in group])
    fallback = np.array([g not in calibration.cohort_radii for g in group]) if mode == "cohort" else np.zeros(len(pred), dtype=bool)
    return pred - radii, pred + radii, fallback


def metrics(y_true, lower, upper, groups, fallback):
    y, lo, hi = (np.asarray(x, dtype=float) for x in (y_true, lower, upper))
    groups, fallback = np.asarray(groups, dtype=str), np.asarray(fallback, dtype=bool)
    if not (y.ndim == lo.ndim == hi.ndim == groups.ndim == fallback.ndim == 1 and
            len(y) == len(lo) == len(hi) == len(groups) == len(fallback) and len(y) > 0):
        raise ValueError("metric inputs must be equally sized nonempty 1-D arrays")
    if not np.all(np.isfinite(y)) or np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo > hi):
        raise ValueError("invalid interval")
    def summarize(mask):
        width = hi[mask] - lo[mask]
        finite = np.isfinite(width)
        return {"n": int(mask.sum()), "coverage": float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask]))),
                "mean_finite_width": float(width[finite].mean()) if finite.any() else None,
                "infinite_intervals": int((~finite).sum()), "fallbacks": int(fallback[mask].sum())}
    return {"overall": summarize(np.ones(len(y), dtype=bool)),
            "cohorts": {str(g): summarize(groups == g) for g in np.unique(groups)}}
