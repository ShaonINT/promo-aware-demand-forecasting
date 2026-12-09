"""Load and check the pre-computed files in app/data.

The app never trains or runs a model. Everything it shows comes from files
written by ``promo-forecast export``; this module reads them once, checks the
data contract, and derives the few view-level numbers the pages need.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"

FORECAST_COLS = {
    "unique_id", "store_nbr", "family", "ds", "onpromotion", "is_holiday",
    "yhat", "lo80", "hi80", "lo95", "hi95", "scenario_with_promo", "scenario_no_promo",
}  # fmt: skip
HISTORY_COLS = {"unique_id", "store_nbr", "family", "ds", "y", "onpromotion", "is_closed"}
TABLES = (
    "leaderboard_selection",
    "holdout",
    "subsets_selection",
    "conformal_holdout",
    "stocking_holdout",
    "promo_within_series_selection",
    "diebold_mariano_selection",
    "tuning_addendum",
)

# Display names for model ids
MODEL_LABELS = {
    "ensemble": "Ensemble (XGBoost + LightGBM + TFT)",
    "ensemble_tuned": "Ensemble, tuned LightGBM",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "lightgbm_tuned": "LightGBM, tuned",
    "tft": "Temporal Fusion Transformer",
    "nhits": "N-HiTS",
    "chronos_bolt": "Chronos-Bolt (zero-shot)",
    "auto_ets": "AutoETS",
    "auto_arima": "AutoARIMA",
    "auto_theta": "AutoTheta",
    "mstl": "MSTL",
    "ridge": "Ridge regression",
    "adida": "ADIDA",
    "seasonal_naive": "Seasonal naive (last week)",
    "naive": "Naive (last value)",
    "moving_average_28": "28-day moving average",
}


class DataContractError(RuntimeError):
    """The files in app/data do not match what the app expects."""


@dataclass(frozen=True)
class AppData:
    forecast: pd.DataFrame
    history: pd.DataFrame
    stores: pd.DataFrame
    tables: dict[str, pd.DataFrame]
    meta: dict


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def check_contract(data: AppData) -> None:
    """Raise DataContractError if the files are incomplete or inconsistent."""
    fc, hist, meta = data.forecast, data.history, data.meta
    missing = FORECAST_COLS - set(fc.columns)
    if missing:
        raise DataContractError(f"forecast.parquet lacks {sorted(missing)}")
    missing = HISTORY_COLS - set(hist.columns)
    if missing:
        raise DataContractError(f"history.parquet lacks {sorted(missing)}")
    n_days = fc["ds"].nunique()
    if n_days != 16 or len(fc) != meta["n_series"] * n_days:
        raise DataContractError("forecast must hold 16 days for every series")
    if fc[["yhat", "lo80", "hi80", "lo95", "hi95"]].isna().any().any():
        raise DataContractError("forecast has missing values")
    ordered = (
        (fc["lo95"] <= fc["lo80"] + 1e-9)
        & (fc["lo80"] <= fc["yhat"] + 1e-9)
        & (fc["yhat"] <= fc["hi80"] + 1e-9)
        & (fc["hi80"] <= fc["hi95"] + 1e-9)
    )
    if not ordered.all():
        raise DataContractError("ranges are not nested around the forecast")
    if hist["ds"].max() >= fc["ds"].min():
        raise DataContractError("history overlaps the forecast window")
    if set(hist["unique_id"]) != set(fc["unique_id"]):
        raise DataContractError("history and forecast cover different series")
    if str(fc["ds"].min().date()) != meta["forecast_start"]:
        raise DataContractError("meta.json forecast_start does not match the forecast")


@st.cache_data(show_spinner=False)
def load(data_dir: str = str(DATA_DIR)) -> AppData:
    d = Path(data_dir)
    data = AppData(
        forecast=pd.read_parquet(d / "forecast.parquet"),
        history=pd.read_parquet(d / "history.parquet"),
        stores=pd.read_parquet(d / "stores.parquet"),
        tables={t: pd.read_csv(d / f"{t}.csv") for t in TABLES},
        meta=json.loads((d / "meta.json").read_text()),
    )
    check_contract(data)
    return data


def upper_bound(yhat: pd.Series, onpromotion: pd.Series, quantiles: dict, level: str) -> np.ndarray:
    """Upper end of the conformal range: expm1(log1p(yhat) + q).

    ``quantiles`` is either the promotion-aware dict (keys ``normal``/``promo``)
    or the pooled one (key ``all``).
    """
    if "all" in quantiles:
        q = np.full(len(yhat), quantiles["all"][level])
    else:
        q = np.where(
            onpromotion.to_numpy() > 0, quantiles["promo"][level], quantiles["normal"][level]
        )
    return np.expm1(np.log1p(yhat.to_numpy(float)) + q)


def fmt_units(x: float) -> str:
    """Compact unit count: 1.2M, 35.4k, 812."""
    a = abs(x)
    if a >= 1e6:
        return f"{x / 1e6:.2f}M"
    if a >= 1e4:
        return f"{x / 1e3:.1f}k"
    return f"{x:,.0f}"
