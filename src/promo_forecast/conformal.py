"""Split conformal prediction intervals for the chosen model.

Calibration uses the chosen model's out-of-sample forecasts on the selection
folds 1-6 only. Coverage and width are then measured on the locked holdout
folds 7-8, which play no part in calibration.

Scores are absolute errors on the log1p scale, ``s = |log1p(y) - log1p(yhat)|``,
so an interval is multiplicative around the forecast:
``[expm1(log1p(yhat) - q), expm1(log1p(yhat) + q)]``, with the lower end
clipped at 0. The quantile ``q`` for level ``1 - alpha`` is the
``ceil((n + 1)(1 - alpha))``-th smallest of the ``n`` calibration scores.

Two methods are compared:

- ``pooled``: one quantile per level for every forecast.
- ``promo_aware``: separate quantiles for promotion days and normal days
  (Mondrian conformal, grouped by a flag known in advance).

The guarantee assumes calibration and test errors are exchangeable. Time
series break that, so the holdout coverage is the evidence that matters.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from promo_forecast import config

LEVELS = (0.80, 0.95)
METHODS = ("pooled", "promo_aware")


def log_scores(y, yhat) -> np.ndarray:
    """Absolute errors on the log1p scale."""
    return np.abs(np.log1p(np.asarray(y, float)) - np.log1p(np.asarray(yhat, float)))


def conformal_quantile(scores, level: float) -> float:
    """Finite-sample split-conformal quantile for coverage ``level``."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((n + 1) * level)
    if k > n:
        return float("inf")
    return float(s[k - 1])


def group_key(df: pd.DataFrame, method: str) -> pd.Series:
    """Calibration group for each row under ``method``."""
    if method == "pooled":
        return pd.Series("all", index=df.index)
    if method == "promo_aware":
        return np.where(df["onpromotion"] > 0, "promo", "normal")
    raise ValueError(f"Unknown method {method!r}")


def calibrate(cal: pd.DataFrame, levels=LEVELS, methods=METHODS) -> dict:
    """Quantiles per method, group and level from calibration rows (y, yhat, onpromotion)."""
    scores = log_scores(cal["y"], cal["yhat"])
    out = {}
    for m in methods:
        keys = pd.Series(group_key(cal, m), index=cal.index)
        out[m] = {
            g: {
                "n": int((keys == g).sum()),
                **{
                    f"{lv:.2f}": conformal_quantile(scores[(keys == g).to_numpy()], lv)
                    for lv in levels
                },
            }
            for g in sorted(keys.unique())
        }
    return out


def intervals(df: pd.DataFrame, quantiles: dict, method: str, level: float) -> pd.DataFrame:
    """Add ``lo``/``hi`` columns for ``method`` at ``level``."""
    keys = pd.Series(group_key(df, method), index=df.index)
    q = keys.map({g: v[f"{level:.2f}"] for g, v in quantiles[method].items()}).to_numpy()
    base = np.log1p(df["yhat"].to_numpy(float))
    return df.assign(lo=np.maximum(np.expm1(base - q), 0.0), hi=np.expm1(base + q))


def interval_score(y, lo, hi, alpha: float) -> np.ndarray:
    """Winkler interval score (lower is better): width plus miss penalties."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def evaluate(test: pd.DataFrame, quantiles: dict, levels=LEVELS, methods=METHODS) -> pd.DataFrame:
    """Coverage, width and interval score per method, level and day type."""
    rows = []
    for m in methods:
        for lv in levels:
            iv = intervals(test, quantiles, m, lv)
            iv = iv.assign(
                covered=(iv["y"] >= iv["lo"]) & (iv["y"] <= iv["hi"]),
                width=iv["hi"] - iv["lo"],
                iscore=interval_score(iv["y"], iv["lo"], iv["hi"], 1 - lv),
                day=np.where(iv["onpromotion"] > 0, "promo", "normal"),
            )
            for day, g in [("all", iv), *iv.groupby("day")]:
                rows.append(
                    {
                        "method": m,
                        "level": lv,
                        "day": day,
                        "n": len(g),
                        "coverage": g["covered"].mean(),
                        "coverage_gap": g["covered"].mean() - lv,
                        "mean_width": g["width"].mean(),
                        "median_width": g["width"].median(),
                        "mean_interval_score": g["iscore"].mean(),
                    }
                )
    return pd.DataFrame(rows)


def stocking_eval(test: pd.DataFrame, quantiles: dict, levels=LEVELS, methods=METHODS):
    """Holdout results of stocking each series-day to the interval's upper end.

    ``hi`` is used as an order-up-to level: ``service_level`` is the share of
    series-days with no shortfall (y <= hi), ``fill_rate`` the share of units
    sold that the stock covered, and ``buffer_units`` the stock held above the
    point forecast (hi - yhat), summed per day.
    """
    rows = []
    for m in methods:
        for lv in levels:
            iv = intervals(test, quantiles, m, lv)
            iv = iv.assign(day=np.where(iv["onpromotion"] > 0, "promo", "normal"))
            n_days = iv[["fold", "ds"]].drop_duplicates().shape[0] if "fold" in iv else 1
            for day, g in [("all", iv), *iv.groupby("day")]:
                y, hi = g["y"].to_numpy(float), g["hi"].to_numpy(float)
                rows.append(
                    {
                        "method": m,
                        "level": lv,
                        "day": day,
                        "n": len(g),
                        "service_level": float((y <= hi).mean()),
                        "fill_rate": float(np.minimum(y, hi).sum() / y.sum()),
                        "buffer_units_per_day": float((hi - g["yhat"]).sum() / n_days),
                    }
                )
    return pd.DataFrame(rows)


def coverage_by_fold(test: pd.DataFrame, quantiles: dict, levels=LEVELS, methods=METHODS):
    """Coverage per holdout fold, to show how stable it is."""
    rows = []
    for m in methods:
        for lv in levels:
            iv = intervals(test, quantiles, m, lv)
            cov = ((iv["y"] >= iv["lo"]) & (iv["y"] <= iv["hi"])).groupby(iv["fold"]).mean()
            for fold, c in cov.items():
                rows.append({"method": m, "level": lv, "fold": int(fold), "coverage": c})
    return pd.DataFrame(rows)


def run(paths=None) -> dict:
    """Calibrate the chosen model on folds 1-6 and evaluate on folds 7-8."""
    from promo_forecast import report  # noqa: PLC0415
    from promo_forecast.config import Paths  # noqa: PLC0415

    paths = paths or Paths()
    sel = json.loads(paths.selection_file.read_text())
    model = sel["chosen"]
    panel = pd.read_parquet(paths.panel_file)

    cal = report.scored_points(paths, panel, "benchmark")
    cal = cal[(cal["model"] == model) & cal["fold"].isin(config.SELECTION_FOLDS)]
    test = report.scored_points(paths, panel, "holdout")
    test = test[(test["model"] == model) & test["fold"].isin(config.HOLDOUT_FOLDS)]
    if cal.empty or test.empty:
        raise RuntimeError(f"Need {model} forecasts on folds 1-6 and 7-8")

    q = calibrate(cal)
    ev = evaluate(test, q)
    by_fold = coverage_by_fold(test, q)
    stock = stocking_eval(test, q)

    tables = paths.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    ev.to_csv(tables / "conformal_holdout.csv", index=False)
    by_fold.to_csv(tables / "conformal_holdout_by_fold.csv", index=False)
    stock.to_csv(tables / "stocking_holdout.csv", index=False)
    paths.figures.mkdir(parents=True, exist_ok=True)
    report.fig_conformal(ev, paths.figures / "conformal_coverage.png")

    out = {
        "model": model,
        "calibration_folds": list(config.SELECTION_FOLDS),
        "evaluation_folds": list(config.HOLDOUT_FOLDS),
        "score": "abs(log1p(y) - log1p(yhat))",
        "levels": list(LEVELS),
        "quantiles": q,
        "holdout": ev.round(5).to_dict("records"),
    }
    (paths.results / "conformal.json").write_text(json.dumps(out, indent=2))
    return out
