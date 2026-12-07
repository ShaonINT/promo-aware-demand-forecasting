"""Global machine-learning models with mlforecast: one model across all series.

All three share the same features, built only from data known at the cutoff:

- target lags 1-7, 14, 21, 28 and rolling means/std of lag 1 and lag 7,
  computed on ``log1p(sales)`` and filled recursively over the horizon
- static: store number and product family (categorical)
- known in advance: promotions (raw and log), holiday, event, work-day and
  closure flags, calendar (day of week, day of month, month, day of year,
  payday)
- oil: last price on or before the cutoff, held flat (see ``features``)

The target is ``log1p(sales)``, so squared error on it is the RMSLE objective.
Hyperparameters are fixed defaults; nothing is tuned on the folds.
"""

from __future__ import annotations

from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd
from mlforecast.target_transforms import GlobalSklearnTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from promo_forecast import config
from promo_forecast.features import exog_frame
from promo_forecast.models.base import ForecastModel

LAGS = [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]
LAG_TRANSFORMS = {
    1: [RollingMean(window_size=7), RollingMean(window_size=28), RollingStd(window_size=7)],
    7: [RollingMean(window_size=4 * 7)],
}
STATIC = ["store_nbr", "family"]
ONE_HOT = ["store_nbr", "family", "dayofweek", "month"]


def _log1p_transform() -> GlobalSklearnTransformer:
    return GlobalSklearnTransformer(
        FunctionTransformer(func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    )


def _ridge_pipeline():
    """Ridge needs one-hot categoricals, scaled numerics and no missing values."""
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ONE_HOT)],
        remainder=make_pipeline(
            FunctionTransformer(lambda x: np.nan_to_num(np.asarray(x, float))), StandardScaler()
        ),
    )
    return make_pipeline(pre, Ridge(alpha=1.0))


class MLModel(ForecastModel):
    """A global mlforecast model in the common interface."""

    model_family = "ml"
    uses_oil = True

    def __init__(
        self,
        name: str,
        estimator: Callable[[], object],
        window_days: int = 730,
        categorical: bool = True,
        description: str = "",
    ) -> None:
        self.name = name
        self.estimator = estimator
        self.window_days = window_days
        self.categorical = categorical
        self.description = description

    def params(self):
        return {
            "window_days": self.window_days,
            "lags": LAGS,
            "lag_transforms": {k: [type(t).__name__ for t in v] for k, v in LAG_TRANSFORMS.items()},
            "target": "log1p",
            "strategy": "recursive",
            "spec": self.description,
        }

    def _frame(self, rows: pd.DataFrame, cutoff, oil) -> pd.DataFrame:
        ex = exog_frame(rows, cutoff, oil)
        ex["log_onpromotion"] = np.log1p(ex["onpromotion"])
        if "oil" in ex:
            ex["oil"] = ex["oil"].astype(float)
        return ex

    def _cast(self, df: pd.DataFrame, cats: dict) -> pd.DataFrame:
        for c, levels in cats.items():
            df[c] = pd.Categorical(df[c].astype(str), categories=levels)
        return df

    def fit_predict(self, train, future, horizon, oil=None):
        cutoff = train["ds"].max()
        tr = train[train["ds"] > cutoff - pd.Timedelta(days=self.window_days)]
        cats = {c: sorted(train[c].astype(str).unique()) for c in STATIC}

        df = tr[["unique_id", "ds", "y", *STATIC]].merge(
            self._frame(tr, cutoff, oil), on=["unique_id", "ds"]
        )
        x_future = self._frame(future, cutoff, oil)
        if self.categorical:
            df = self._cast(df, cats)
        else:
            df[STATIC] = df[STATIC].astype(str)

        fcst = MLForecast(
            models={self.name: self.estimator()},
            freq="D",
            lags=LAGS,
            lag_transforms=LAG_TRANSFORMS,
            target_transforms=[_log1p_transform()],
        )
        fcst.fit(df, static_features=STATIC, dropna=True)
        out = fcst.predict(h=horizon, X_df=x_future)
        return out.rename(columns={self.name: "yhat"})[["unique_id", "ds", "yhat"]]


def ml_models() -> dict[str, Callable[[], ForecastModel]]:
    """Factories for the ML line-up."""
    seed = config.SEED
    return {
        "lightgbm": lambda: MLModel(
            "lightgbm",
            lambda: lgb.LGBMRegressor(
                n_estimators=600,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=seed,
                verbosity=-1,
            ),
            description="LGBMRegressor(600 trees, lr 0.05, 63 leaves)",
        ),
        "xgboost": lambda: MLModel(
            "xgboost",
            lambda: xgb.XGBRegressor(
                n_estimators=600,
                learning_rate=0.05,
                max_depth=8,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                enable_categorical=True,
                max_cat_to_onehot=1,
                random_state=seed,
            ),
            description="XGBRegressor(600 trees, lr 0.05, depth 8, hist, native categoricals)",
        ),
        "ridge": lambda: MLModel(
            "ridge",
            _ridge_pipeline,
            categorical=False,
            description="Ridge(alpha=1) on one-hot store/family/weekday/month + scaled features",
        ),
    }
