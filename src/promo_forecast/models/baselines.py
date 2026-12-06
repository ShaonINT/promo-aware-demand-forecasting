"""Simple baselines: naive, seasonal naive and a 28-day moving average."""

from __future__ import annotations

import numpy as np
import pandas as pd

from promo_forecast.models.base import ForecastModel


class Naive(ForecastModel):
    """Repeat the last observed value for every forecast day."""

    name = "naive"
    model_family = "baseline"

    def fit_predict(self, train, future, horizon, oil=None):
        last = train.sort_values("ds").groupby("unique_id")["y"].last()
        out = future[["unique_id", "ds"]].copy()
        out["yhat"] = out["unique_id"].map(last).to_numpy(float)
        return out


class SeasonalNaive(ForecastModel):
    """Use the value from the same weekday in the last observed week.

    For forecast day ``h`` (1-based) the lag is ``7 * ceil(h / 7)`` days, so
    every forecast reads a date on or before the cutoff.
    """

    name = "seasonal_naive"
    model_family = "baseline"

    def __init__(self, season_length: int = 7) -> None:
        self.season_length = season_length

    def params(self):
        return {"season_length": self.season_length}

    def fit_predict(self, train, future, horizon, oil=None):
        m = self.season_length
        cutoff = train["ds"].max()
        out = future[["unique_id", "ds"]].copy()
        h = (out["ds"] - cutoff).dt.days.to_numpy()
        lag = m * np.ceil(h / m).astype(int)
        out["_src"] = out["ds"] - pd.to_timedelta(lag, unit="D")
        src = train[["unique_id", "ds", "y"]].rename(columns={"ds": "_src", "y": "yhat"})
        out = out.merge(src, on=["unique_id", "_src"], how="left")
        return out[["unique_id", "ds", "yhat"]]


class MovingAverage(ForecastModel):
    """Mean of the last ``window`` days, flat across the horizon."""

    model_family = "baseline"

    def __init__(self, window: int = 28) -> None:
        self.window = window
        self.name = f"moving_average_{window}"

    def params(self):
        return {"window": self.window}

    def fit_predict(self, train, future, horizon, oil=None):
        cutoff = train["ds"].max()
        recent = train[train["ds"] > cutoff - pd.Timedelta(days=self.window)]
        mean = recent.groupby("unique_id")["y"].mean()
        out = future[["unique_id", "ds"]].copy()
        out["yhat"] = out["unique_id"].map(mean).to_numpy(float)
        return out
