"""Accuracy metrics and stratified scoring.

All metrics take actuals ``y`` and forecasts ``yhat`` on the original sales
scale. Forecasts are expected to be non-negative (the harness clips them).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ("rmsle", "mae", "wape", "bias")


def rmsle(y: np.ndarray, yhat: np.ndarray) -> float:
    """Root mean squared logarithmic error (the Kaggle competition metric)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((np.log1p(yhat) - np.log1p(y)) ** 2)))


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(yhat, float) - np.asarray(y, float))))


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|error| / sum(actual).

    Returns NaN when total actual sales are zero.
    """
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = y.sum()
    return float(np.abs(yhat - y).sum() / denom) if denom > 0 else float("nan")


def bias(y: np.ndarray, yhat: np.ndarray) -> float:
    """Relative bias: sum(forecast - actual) / sum(actual). Positive = over-forecast."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = y.sum()
    return float((yhat - y).sum() / denom) if denom > 0 else float("nan")


def score(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """All metrics for one set of points, plus the point count."""
    return {
        "rmsle": rmsle(y, yhat),
        "mae": mae(y, yhat),
        "wape": wape(y, yhat),
        "bias": bias(y, yhat),
        "n": int(len(y)),
    }


def score_strata(df: pd.DataFrame) -> dict:
    """Score a frame with columns ``y``, ``yhat``, ``onpromotion``, ``family``.

    Returns overall, normal-day (onpromotion == 0), promotion-day
    (onpromotion > 0) and per-family metrics.
    """
    out: dict = {"overall": score(df["y"], df["yhat"])}
    normal = df[df["onpromotion"] == 0]
    promo = df[df["onpromotion"] > 0]
    out["normal"] = score(normal["y"], normal["yhat"]) if len(normal) else None
    out["promo"] = score(promo["y"], promo["yhat"]) if len(promo) else None
    if "family" in df.columns:
        out["by_family"] = {
            str(fam): score(g["y"], g["yhat"]) for fam, g in df.groupby("family", sort=True)
        }
    return out
