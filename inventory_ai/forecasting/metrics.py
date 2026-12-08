"""Forecast accuracy metrics.

WAPE (Weighted Absolute Percentage Error) = sum(|actual - forecast|) / sum(actual).
Why WAPE and not MAPE: MAPE divides by each day's actual, so a day with usage 1
and forecast 3 counts as a 200% error and dominates. Days with zero usage make
MAPE infinite. WAPE weights errors by volume, which is what matters for stock.
Why not only RMSE: RMSE is in units (litres vs pieces), so it cannot be compared
across items; WAPE is a percentage.
"""
from __future__ import annotations

import numpy as np


def wape(actual, forecast) -> float:
    """Example: actual [100, 200], forecast [110, 180] -> (10 + 20) / 300 = 0.10 (10%)."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    total = np.abs(actual).sum()
    return float(np.abs(actual - forecast).sum() / total) if total > 0 else float("nan")


def bias(actual, forecast) -> float:
    """Positive = we forecast too much on average, negative = too little."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    total = np.abs(actual).sum()
    return float((forecast - actual).sum() / total) if total > 0 else float("nan")


def interval_coverage(actual, lower, upper) -> float:
    """Share of actual values inside [lower, upper]. For a P10-P90 band the ideal is 0.80."""
    actual = np.asarray(actual, float)
    return float(((actual >= np.asarray(lower)) & (actual <= np.asarray(upper))).mean())
