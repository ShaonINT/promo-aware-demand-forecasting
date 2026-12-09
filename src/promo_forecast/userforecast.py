"""Forecast a user's own daily sales file: check it, backtest, forecast, add ranges.

The flow for one uploaded CSV:

1. ``validate``: required columns, types, duplicates, daily dates, history
   length and size limits. Problems that block a forecast are errors; things
   we fix (gaps filled with zero, short series dropped) are warnings.
2. Three LightGBM fits with the same global features as the benchmark's ML
   models (lags, rolling means, calendar, promotions; log1p target):

   - window(s) A (the 16-day blocks before B; more of them when the file has
     few series) calibrate the conformal ranges,
   - window B (the last 16 days) measures accuracy and checks the ranges
     on days neither the model nor the calibration saw,
   - a final fit on all history forecasts the next 16 days.

   A seasonal-naive baseline (repeat last week) is scored on window B too.
3. Ranges are split conformal on |log1p error|, promotion-aware when the file
   has a promotion column with enough promotion days, pooled otherwise.

Nothing is written to disk: the caller passes bytes and gets a dict back.
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlforecast import MLForecast

from promo_forecast import config
from promo_forecast.conformal import conformal_quantile
from promo_forecast.models.ml import LAG_TRANSFORMS, LAGS, _log1p_transform

HORIZON = 16
MAX_BYTES = 20 * 1024 * 1024
MAX_SERIES = int(os.environ.get("PF_MAX_SERIES", "500"))  # lower on small hosts
MIN_DAYS = 120
MAX_DAYS = 1100
TRAIN_DAYS = 730
MIN_PROMO_CAL = 50
MIN_CAL_POINTS = 60  # enough errors for a finite 95% conformal quantile
MAX_CAL_WINDOWS = 4
REQUIRED = ("date", "series_id", "sales")
PROMO = "on_promotion"
LEVELS = (0.80, 0.95)


class UploadError(ValueError):
    """The file cannot be forecast; ``issues`` lists every blocking problem."""

    def __init__(self, issues: list[str]):
        super().__init__("; ".join(issues))
        self.issues = issues


@dataclass
class Checked:
    history: pd.DataFrame  # unique_id, ds, y, on_promotion
    future: pd.DataFrame  # unique_id, ds, on_promotion (next 16 days)
    has_promo: bool
    checks: list[dict] = field(default_factory=list)


def _check(title: str, detail: str, status: str = "ok") -> dict:
    return {"status": status, "title": title, "detail": detail}


def validate(raw: bytes) -> Checked:
    """Parse and check an uploaded CSV; raise UploadError on blocking problems."""
    if len(raw) > MAX_BYTES:
        raise UploadError([f"File is {len(raw) / 1e6:.1f} MB; the limit is 20 MB."])
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as err:  # noqa: BLE001 - any parse failure is the user's file
        raise UploadError([f"Could not read the file as CSV ({type(err).__name__})."]) from err
    df.columns = [str(c).strip().lower() for c in df.columns]
    if missing := [c for c in REQUIRED if c not in df.columns]:
        raise UploadError(
            [f"Missing column(s): {', '.join(missing)}. Required: date, series_id, sales."]
        )

    issues: list[str] = []
    checks: list[dict] = [
        _check(
            "Required columns found", ", ".join(c for c in df.columns if c in (*REQUIRED, PROMO))
        )
    ]
    has_promo = PROMO in df.columns
    df["ds"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    if (bad := int(df["ds"].isna().sum())) > 0:
        issues.append(f"{bad} row(s) have a date that is not YYYY-MM-DD.")
    df["unique_id"] = df["series_id"].astype(str).str.strip()
    df["y"] = pd.to_numeric(df["sales"], errors="coerce")
    blank_sales = df["sales"].isna()
    if (bad := int((df["y"].isna() & ~blank_sales).sum())) > 0:
        issues.append(f"{bad} sales value(s) are not numbers.")
    if (bad := int((df["y"] < 0).sum())) > 0:
        issues.append(f"{bad} sales value(s) are negative.")
    if has_promo:
        df[PROMO] = pd.to_numeric(df[PROMO], errors="coerce")
        if (bad := int((df[PROMO] < 0).sum() + df[PROMO].isna().sum())) > 0:
            issues.append(f"{bad} on_promotion value(s) are missing, negative or not numbers.")
    else:
        df[PROMO] = 0.0
    if issues:
        raise UploadError(issues)
    if (dup := int(df.duplicated(["unique_id", "ds"]).sum())) > 0:
        raise UploadError(
            [f"{dup} duplicate (series_id, date) row(s). Keep one row per series per day."]
        )

    n_series = df["unique_id"].nunique()
    if n_series > MAX_SERIES:
        raise UploadError([f"{n_series} series; the limit is {MAX_SERIES}."])

    # Rows with sales are history; rows after the last sales date are the future plan.
    last = df.loc[df["y"].notna(), "ds"].max()
    hist = df[df["y"].notna()][["unique_id", "ds", "y", PROMO]]
    fut = df[(df["ds"] > last)][["unique_id", "ds", PROMO]]
    if hist.empty:
        raise UploadError(["No rows with sales found."])

    # Daily grid per series from its first sale to the common last date; gaps become 0.
    first = hist.groupby("unique_id")["ds"].min()
    span = (last - first).dt.days + 1
    short = span[span < MIN_DAYS].index
    if len(short) == n_series:
        raise UploadError([f"Every series has under {MIN_DAYS} days of history."])
    if len(short):
        checks.append(
            _check(
                "Short series left out",
                f"{len(short)} series with under {MIN_DAYS} days of history",
                "warn",
            )
        )
        hist = hist[~hist["unique_id"].isin(short)]
        fut = fut[~fut["unique_id"].isin(short)]
        first = first.drop(short)
    hist = hist[hist["ds"] > last - pd.Timedelta(days=MAX_DAYS)]
    grid = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": uid,
                    "ds": pd.date_range(
                        max(start, last - pd.Timedelta(days=MAX_DAYS - 1)), last, freq="D"
                    ),
                }
            )
            for uid, start in first.items()
        ],
        ignore_index=True,
    )
    filled = grid.merge(hist, on=["unique_id", "ds"], how="left")
    n_gaps = int(filled["y"].isna().sum())
    filled["y"] = filled["y"].fillna(0.0)
    filled[PROMO] = filled[PROMO].fillna(0.0)
    if n_gaps:
        checks.append(
            _check("Missing days filled with zero", f"{n_gaps:,} series-days had no row", "warn")
        )
    else:
        checks.append(_check("Dates are daily and complete", "no missing days inside any series"))
    checks.append(
        _check(
            "Enough history",
            f"{int(span.drop(short).min())} to {int(span.max())} days per series "
            f"({MIN_DAYS} needed)",
        )
    )
    checks.append(_check("Sales are valid", "numbers, zero or more"))

    # Future promotions for the next 16 days
    horizon = pd.date_range(last + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    fgrid = pd.MultiIndex.from_product(
        [sorted(first.index), horizon], names=["unique_id", "ds"]
    ).to_frame(index=False)
    future = fgrid.merge(fut, on=["unique_id", "ds"], how="left")
    if has_promo:
        n_missing = int(future[PROMO].isna().sum())
        if n_missing == len(future):
            checks.append(
                _check(
                    "No promotion plan for the next 16 days",
                    "assumed no promotions; add future rows with on_promotion and empty sales",
                    "warn",
                )
            )
        elif n_missing:
            checks.append(
                _check(
                    "Promotion plan incomplete",
                    f"{n_missing:,} future series-days assumed without promotion",
                    "warn",
                )
            )
        else:
            checks.append(
                _check("Promotions cover the next 16 days", "used as known-in-advance input")
            )
    else:
        checks.append(
            _check("No promotion column", "forecast uses sales history and calendar only", "warn")
        )
    future[PROMO] = future[PROMO].fillna(0.0)

    return Checked(
        history=filled.sort_values(["unique_id", "ds"], ignore_index=True),
        future=future,
        has_promo=has_promo,
        checks=checks,
    )


DEAD_DAYS = 28


def _fit_predict(train: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Global LightGBM on log1p sales; returns unique_id, ds, yhat (clipped at 0)."""
    cutoff = train["ds"].max()
    tr = train[train["ds"] > cutoff - pd.Timedelta(days=TRAIN_DAYS)]
    fcst = MLForecast(
        models={
            "lgbm": lgb.LGBMRegressor(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=config.SEED,
                verbosity=-1,
            )
        },
        freq="D",
        lags=LAGS,
        lag_transforms=LAG_TRANSFORMS,
        date_features=["dayofweek", "day", "month", "dayofyear"],
        target_transforms=[_log1p_transform()],
    )
    df = tr.assign(log_promo=np.log1p(tr[PROMO]))
    fcst.fit(df, static_features=[], dropna=True)
    x = future.assign(log_promo=np.log1p(future[PROMO]))
    out = fcst.predict(h=HORIZON, X_df=x).rename(columns={"lgbm": "yhat"})
    out["yhat"] = out["yhat"].clip(lower=0)
    # Series with no sales in the last 28 days are forecast as 0. Without this, LightGBM's
    # special handling of exact zeros plus recursive lags can turn a dead series into ~15/day.
    recent = train[train["ds"] > cutoff - pd.Timedelta(days=DEAD_DAYS)]
    dead = recent.groupby("unique_id")["y"].sum().loc[lambda x: x <= 0].index
    out.loc[out["unique_id"].isin(dead), "yhat"] = 0.0
    return out[["unique_id", "ds", "yhat"]]


def _seasonal_naive(train: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    last_week = train[train["ds"] > train["ds"].max() - pd.Timedelta(days=7)].copy()
    last_week["dow"] = last_week["ds"].dt.dayofweek
    grid = pd.MultiIndex.from_product(
        [train["unique_id"].unique(), days], names=["unique_id", "ds"]
    ).to_frame(index=False)
    grid["dow"] = grid["ds"].dt.dayofweek
    return (
        grid.merge(last_week[["unique_id", "dow", "y"]], on=["unique_id", "dow"], how="left")
        .rename(columns={"y": "yhat"})
        .fillna({"yhat": 0.0})
    )


def _window(hist: pd.DataFrame, end_offset: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, future_x, actual) for the 16 days ending ``end_offset`` days before the last."""
    last = hist["ds"].max() - pd.Timedelta(days=end_offset)
    start = last - pd.Timedelta(days=HORIZON - 1)
    train = hist[hist["ds"] < start]
    test = hist[(hist["ds"] >= start) & (hist["ds"] <= last)]
    return train, test[["unique_id", "ds", PROMO]], test


def wape(y, yhat) -> float | None:
    """Weighted absolute percentage error; undefined (None) when nothing was sold."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    total = y.sum()
    return float(np.abs(y - yhat).sum() / total) if total > 0 else None


def rmsle(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((np.log1p(y) - np.log1p(np.maximum(yhat, 0))) ** 2)))


def _quantiles(scored: pd.DataFrame, promo_aware: bool) -> dict:
    s = np.abs(np.log1p(scored["y"]) - np.log1p(scored["yhat"]))
    groups = {"all": np.ones(len(scored), bool)}
    if promo_aware:
        p = scored[PROMO].to_numpy() > 0
        groups = {"normal": ~p, "promo": p}
    return {
        g: {f"{lv:.2f}": conformal_quantile(s[m], lv) for lv in LEVELS} | {"n": int(m.sum())}
        for g, m in groups.items()
    }


def _add_ranges(df: pd.DataFrame, q: dict) -> pd.DataFrame:
    key = np.where(df[PROMO] > 0, "promo", "normal") if "promo" in q else np.full(len(df), "all")
    base = np.log1p(df["yhat"].to_numpy(float))
    out = df.copy()
    for lv in LEVELS:
        tag, k = f"{int(lv * 100)}", f"{lv:.2f}"
        qv = pd.Series(key).map({g: v[k] for g, v in q.items()}).to_numpy(float)
        out[f"lo{tag}"] = np.maximum(np.expm1(base - qv), 0.0)
        out[f"hi{tag}"] = np.expm1(base + qv)
    return out


def run(raw: bytes) -> dict:
    """Full pipeline for one upload. Raises UploadError for files that cannot be used."""
    t0 = time.perf_counter()
    c = validate(raw)
    hist = c.history

    # Windows A (one or more, before B): calibration; window B: honest test
    n_series = hist["unique_id"].nunique()
    n_cal = min(MAX_CAL_WINDOWS, -(-MIN_CAL_POINTS // n_series))
    cal_parts, cal_days = [], []
    for i in range(1, n_cal + 1):
        tr_a, x_a, act_a = _window(hist, HORIZON * i)
        if tr_a["ds"].nunique() < max(LAGS) + 28:
            if not cal_parts:
                raise UploadError(
                    ["Not enough history before the test windows to train the model."]
                )
            break
        cal_parts.append(act_a.merge(_fit_predict(tr_a, x_a), on=["unique_id", "ds"]))
        cal_days += [act_a["ds"].min(), act_a["ds"].max()]
    cal = pd.concat(cal_parts, ignore_index=True)
    tr_b, x_b, act_b = _window(hist, 0)
    test = act_b.merge(_fit_predict(tr_b, x_b), on=["unique_id", "ds"])
    naive = act_b.merge(
        _seasonal_naive(tr_b, pd.DatetimeIndex(sorted(act_b["ds"].unique()))),
        on=["unique_id", "ds"],
    )

    promo_aware = (
        c.has_promo
        and int((cal[PROMO] > 0).sum()) >= MIN_PROMO_CAL
        and int((cal[PROMO] == 0).sum()) >= MIN_PROMO_CAL
    )
    q = _quantiles(cal, promo_aware)
    test_r = _add_ranges(test, q)
    coverage = {
        f"{int(lv * 100)}": float(
            (
                (test_r["y"] >= test_r[f"lo{int(lv * 100)}"])
                & (test_r["y"] <= test_r[f"hi{int(lv * 100)}"])
            ).mean()
        )
        for lv in LEVELS
    }

    final = _add_ranges(c.future.merge(_fit_predict(hist, c.future), on=["unique_id", "ds"]), q)

    per_series = (
        test.groupby("unique_id")
        .apply(
            lambda g: pd.Series({"wape": wape(g["y"], g["yhat"]), "actual": g["y"].sum()}),
            include_groups=False,
        )
        .reset_index()
    )
    fsum = final.groupby("unique_id", as_index=False).agg(
        forecast=("yhat", "sum"), promo_days=(PROMO, lambda x: int((x > 0).sum()))
    )
    per_series = per_series.merge(fsum, on="unique_id").sort_values("forecast", ascending=False)
    hist_tail = hist[hist["ds"] > hist["ds"].max() - pd.Timedelta(days=56)]

    def recs(df: pd.DataFrame) -> list[dict]:
        out = df.copy()
        if "ds" in out:
            out["ds"] = out["ds"].dt.strftime("%Y-%m-%d")
        out = out.round(4)
        return out.astype(object).where(out.notna(), None).to_dict("records")

    return {
        "summary": {
            "n_series": int(hist["unique_id"].nunique()),
            "history_start": hist["ds"].min().strftime("%Y-%m-%d"),
            "history_end": hist["ds"].max().strftime("%Y-%m-%d"),
            "n_rows": int(len(hist)),
            "forecast_start": final["ds"].min().strftime("%Y-%m-%d"),
            "forecast_end": final["ds"].max().strftime("%Y-%m-%d"),
            "forecast_units": float(final["yhat"].sum()),
            "ranges": "promotion-aware" if promo_aware else "pooled",
            "seconds": round(time.perf_counter() - t0, 2),
        },
        "checks": c.checks,
        "backtest": {
            "window": [
                act_b["ds"].min().strftime("%Y-%m-%d"),
                act_b["ds"].max().strftime("%Y-%m-%d"),
            ],
            "model": {
                "wape": wape(test["y"], test["yhat"]),
                "rmsle": rmsle(test["y"], test["yhat"]),
            },
            "baseline": {
                "wape": wape(naive["y"], naive["yhat"]),
                "rmsle": rmsle(naive["y"], naive["yhat"]),
                "name": "Seasonal naive (repeat last week)",
            },
            "coverage": coverage,
            "calibration_window": [
                min(cal_days).strftime("%Y-%m-%d"),
                max(cal_days).strftime("%Y-%m-%d"),
            ],
            "calibration_points": int(len(cal)),
        },
        "series": recs(per_series),
        "history": recs(hist_tail[["unique_id", "ds", "y", PROMO]]),
        "forecast": recs(final[["unique_id", "ds", PROMO, "yhat", "lo80", "hi80", "lo95", "hi95"]]),
    }
