"""A tiny synthetic panel with known answers, for tests and CI.

Four series over 300 days, shaped like the real panel:

- ``1__CONST``: always 10
- ``1__WEEKLY``: 10 + 2 x day-of-week (Monday = 0), promotions every 5th day
- ``2__CONST``: always 5
- ``2__ZERO``: always 0 (like a family a store never sells)

Plus an oil series with weekend gaps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START = "2020-01-06"  # a Monday
N_DAYS = 300


def synthetic_panel(n_days: int = N_DAYS, start: str = START) -> pd.DataFrame:
    """Build the synthetic panel with every column the real panel has."""
    ds = pd.date_range(start, periods=n_days, freq="D")
    rows = []
    specs = {
        (1, "CONST"): lambda d: np.full(len(d), 10.0),
        (1, "WEEKLY"): lambda d: 10.0 + 2.0 * d.dayofweek.to_numpy(),
        (2, "CONST"): lambda d: np.full(len(d), 5.0),
        (2, "ZERO"): lambda d: np.zeros(len(d)),
    }
    for (store, fam), fn in specs.items():
        promo = (np.arange(len(ds)) % 5 == 0).astype(int) if fam == "WEEKLY" else 0
        rows.append(
            pd.DataFrame(
                {
                    "unique_id": f"{store}__{fam}",
                    "store_nbr": store,
                    "family": fam,
                    "ds": ds,
                    "y": fn(ds),
                    "onpromotion": promo,
                    "is_closed": 0,
                    "is_holiday": 0,
                    "is_national_holiday": 0,
                    "is_event": 0,
                    "is_workday": 0,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def synthetic_oil(n_days: int = N_DAYS, start: str = START) -> pd.DataFrame:
    """Oil prices on weekdays only, rising by 0.1 a day."""
    ds = pd.date_range(start, periods=n_days, freq="D")
    oil = pd.DataFrame({"ds": ds, "oil": 50.0 + 0.1 * np.arange(n_days)})
    return oil[oil["ds"].dt.dayofweek < 5].reset_index(drop=True)
