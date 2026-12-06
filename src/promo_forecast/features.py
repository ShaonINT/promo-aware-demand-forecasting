"""Cutoff-safe exogenous features.

Only three kinds of information may describe a forecast date:

1. its calendar (day of week, month, paydays),
2. columns known in advance (promotions, holidays, closures), and
3. values observed on or before the cutoff (here: the oil price), held flat
   across the forecast window.

Lags and rolling statistics of sales are built by the ML models from the
training frame only, and filled recursively over the horizon. The leakage
tests replace every post-cutoff sale and oil value with junk and check that
nothing produced here, or any forecast, changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from promo_forecast.models.base import KNOWN_FUTURE


def calendar_features(ds: pd.Series) -> pd.DataFrame:
    """Calendar columns for a series of dates.

    ``is_payday`` marks the 15th and the last day of the month, when public
    sector wages are paid in Ecuador (per the competition notes).
    """
    ds = pd.to_datetime(ds)
    return pd.DataFrame(
        {
            "dayofweek": ds.dt.dayofweek.astype(np.int8),
            "dayofmonth": ds.dt.day.astype(np.int8),
            "month": ds.dt.month.astype(np.int8),
            "dayofyear": ds.dt.dayofyear.astype(np.int16),
            "is_payday": ((ds.dt.day == 15) | ds.dt.is_month_end).astype(np.int8),
        },
        index=ds.index,
    )


def oil_feature(ds: pd.Series, oil: pd.DataFrame, cutoff: pd.Timestamp) -> np.ndarray:
    """Last oil price known for each date, never using prices after ``cutoff``.

    For dates on or before the cutoff this is the last price observed on or
    before that date; for dates after it, the last price on or before the
    cutoff. Prices after the cutoff are dropped before anything else happens.
    """
    known = oil[(oil["ds"] <= cutoff) & oil["oil"].notna()].sort_values("ds")
    if known.empty:
        return np.full(len(ds), np.nan)
    lookup = pd.to_datetime(ds).clip(upper=cutoff)
    idx = np.searchsorted(known["ds"].to_numpy(), lookup.to_numpy(), side="right") - 1
    vals = known["oil"].to_numpy()
    out = np.where(idx >= 0, vals[np.clip(idx, 0, None)], np.nan)
    return out


def exog_frame(
    frame: pd.DataFrame, cutoff: pd.Timestamp, oil: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Exogenous columns for every row of ``frame`` (train or future rows).

    Uses only ``unique_id``, ``ds`` and the known-in-advance columns of
    ``frame``; never ``y``.
    """
    cols = ["unique_id", "ds"] + [c for c in KNOWN_FUTURE if c in frame.columns]
    out = frame[cols].copy()
    out = pd.concat([out, calendar_features(out["ds"])], axis=1)
    if oil is not None:
        out["oil"] = oil_feature(out["ds"], oil, cutoff)
    return out
