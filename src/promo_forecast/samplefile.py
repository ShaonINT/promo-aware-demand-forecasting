"""A synthetic sample upload: daily sales for a few store-product series.

Synthetic on purpose, so the public app never ships raw Kaggle rows. Each
series has a level, weekly and yearly seasonality, a trend, noise, and
promotions that lift sales by a series-specific amount. The last 16 rows per
series carry the promotion plan with empty sales, which is how a user tells
the app which future days are on promotion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from promo_forecast import config

STORES = ("North", "Centre", "South")
PRODUCTS = ("Beverages", "Dairy", "Produce", "Snacks")


def make_sample(end: str = "2025-06-30", days: int = 730, horizon: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    dates = pd.date_range(end=pd.Timestamp(end), periods=days, freq="D")
    future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    all_dates = dates.append(future)
    t = np.arange(len(all_dates))
    rows = []
    for store in STORES:
        for product in PRODUCTS:
            level = rng.uniform(40, 400)
            weekly = 1 + rng.uniform(0.1, 0.35) * np.isin(all_dates.dayofweek, [4, 5, 6])
            yearly = 1 + 0.12 * np.sin(
                2 * np.pi * (all_dates.dayofyear - rng.integers(0, 365)) / 365.25
            )
            trend = 1 + rng.uniform(-0.1, 0.25) * t / len(t)
            lift = rng.uniform(0.15, 0.6)
            promo = np.zeros(len(t))
            for start in rng.choice(len(t) - 7, size=len(t) // 30, replace=False):
                promo[start : start + rng.integers(3, 8)] = rng.integers(1, 12)
            mean = level * weekly * yearly * trend * (1 + lift * (promo > 0))
            sales = rng.poisson(mean * rng.lognormal(0, 0.12, len(t))).astype(float)
            sales[(all_dates.month == 1) & (all_dates.day == 1)] = 0.0  # closed on New Year's Day
            sales[days:] = np.nan
            rows.append(
                pd.DataFrame(
                    {
                        "date": all_dates.strftime("%Y-%m-%d"),
                        "series_id": f"{store} | {product}",
                        "sales": sales,
                        "on_promotion": promo.astype(int),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)
