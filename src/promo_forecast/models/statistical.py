"""Local statistical models from statsforecast, one fit per series.

Each model is fit on a recent window of history (``window_days``), on
``log1p(sales)`` by default because RMSLE is the target metric, and
back-transformed with ``expm1``. ADIDA works on raw counts, as intended for
intermittent demand. A series the model cannot fit (for example one that is
all zeros) falls back to a naive forecast; the number of fallbacks is not
reported by statsforecast, so the fallback is kept deliberately simple.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import ADIDA, MSTL, AutoARIMA, AutoETS, AutoTheta, Naive

from promo_forecast.models.base import ForecastModel


def _n_jobs() -> int:
    return int(os.environ.get("PF_N_JOBS", "-1"))


class StatsModel(ForecastModel):
    """Wrap a statsforecast model in the common interface."""

    model_family = "statistical"

    def __init__(
        self,
        name: str,
        factory: Callable[[], object],
        window_days: int | None = 1096,
        log_target: bool = True,
        description: str = "",
    ) -> None:
        self.name = name
        self.factory = factory
        self.window_days = window_days
        self.log_target = log_target
        self.description = description

    def params(self):
        return {
            "window_days": self.window_days,
            "log_target": self.log_target,
            "spec": self.description,
        }

    def fit_predict(self, train, future, horizon, oil=None):
        df = train[["unique_id", "ds", "y"]]
        if self.window_days:
            cutoff = df["ds"].max()
            df = df[df["ds"] > cutoff - pd.Timedelta(days=self.window_days)]
        df = df.copy()
        if self.log_target:
            df["y"] = np.log1p(df["y"])
        model = self.factory()
        sf = StatsForecast(models=[model], freq="D", n_jobs=_n_jobs(), fallback_model=Naive())
        fc = sf.forecast(h=horizon, df=df)
        col = [c for c in fc.columns if c not in ("unique_id", "ds")][0]
        fc = fc.rename(columns={col: "yhat"})[["unique_id", "ds", "yhat"]]
        if self.log_target:
            fc["yhat"] = np.expm1(fc["yhat"])
        return fc


def statistical_models() -> dict[str, Callable[[], ForecastModel]]:
    """Factories for the statistical line-up."""
    return {
        "auto_ets": lambda: StatsModel(
            "auto_ets", lambda: AutoETS(season_length=7), 1096, True, "AutoETS(season_length=7)"
        ),
        "auto_arima": lambda: StatsModel(
            "auto_arima",
            lambda: AutoARIMA(season_length=7, approximation=True, max_p=3, max_q=3),
            365,
            True,
            "AutoARIMA(season_length=7, approximation=True, max_p=3, max_q=3), stepwise, "
            "last 365 days (tuned down: the default on 730 days took ~54 min)",
        ),
        "auto_theta": lambda: StatsModel(
            "auto_theta",
            lambda: AutoTheta(season_length=7),
            1096,
            True,
            "AutoTheta(season_length=7)",
        ),
        "mstl": lambda: StatsModel(
            "mstl",
            lambda: MSTL(season_length=[7, 365]),
            1096,
            True,
            "MSTL(season_length=[7, 365]), AutoETS trend",
        ),
        "adida": lambda: StatsModel("adida", lambda: ADIDA(), 1096, False, "ADIDA() on raw sales"),
    }
