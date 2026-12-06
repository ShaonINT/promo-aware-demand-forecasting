"""Build the tidy store x family x date panel.

The panel has one row per series and day, with no gaps:

- ``unique_id``: ``"<store_nbr>__<family>"``
- ``store_nbr``, ``family``, ``ds`` (date), ``y`` (sales), ``onpromotion``
- ``is_closed``: 1 on dates missing for *every* store in the raw file
  (such as 25 December); sales and promotions are 0 on those days
- holiday flags known in advance: ``is_holiday`` (national, or regional/local
  matching the store's state/city), ``is_national_holiday``, ``is_event``,
  ``is_workday`` (a weekend made into a working day)

Oil prices and transactions are *not* in the panel. Oil is kept in a separate
frame and only read through cutoff-aware helpers in ``features``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from promo_forecast.config import Paths

HOLIDAY_TYPES = {"Holiday", "Transfer", "Additional", "Bridge"}


def read_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the six raw Kaggle CSVs with parsed dates."""
    raw_dir = Path(raw_dir)
    out = {}
    for name in ("train", "test", "stores", "oil", "holidays_events", "transactions"):
        path = raw_dir / f"{name}.csv"
        parse = ["date"] if name != "stores" else None
        out[name] = pd.read_csv(path, parse_dates=parse)
    return out


def make_uid(store_nbr: pd.Series, family: pd.Series) -> pd.Series:
    """Series id used everywhere: store number and family joined by '__'."""
    return store_nbr.astype(str) + "__" + family.astype(str)


def holiday_flags(
    holidays: pd.DataFrame, stores: pd.DataFrame, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Per store and date holiday flags.

    Follows the competition's notes: a ``transferred`` holiday is a normal day,
    a ``Transfer`` row is the day it is actually celebrated, ``Bridge`` and
    ``Additional`` days are days off, and ``Work Day`` is a weekend made into
    a working day.
    """
    h = holidays.copy()
    off = h[h["type"].isin(HOLIDAY_TYPES) & ~h["transferred"].astype(bool)]

    nat = off.loc[off["locale"] == "National", "date"].unique()
    events = h.loc[(h["type"] == "Event") & (h["locale"] == "National"), "date"].unique()
    workdays = h.loc[h["type"] == "Work Day", "date"].unique()

    grid = pd.MultiIndex.from_product(
        [stores["store_nbr"].to_numpy(), dates], names=["store_nbr", "ds"]
    ).to_frame(index=False)
    grid = grid.merge(stores[["store_nbr", "city", "state"]], on="store_nbr", how="left")

    reg = off.loc[off["locale"] == "Regional", ["date", "locale_name"]].drop_duplicates()
    reg = reg.rename(columns={"date": "ds", "locale_name": "state"}).assign(_reg=1)
    loc = off.loc[off["locale"] == "Local", ["date", "locale_name"]].drop_duplicates()
    loc = loc.rename(columns={"date": "ds", "locale_name": "city"}).assign(_loc=1)
    grid = grid.merge(reg, on=["ds", "state"], how="left").merge(loc, on=["ds", "city"], how="left")

    grid["is_national_holiday"] = grid["ds"].isin(nat).astype(np.int8)
    grid["is_holiday"] = (
        (grid["is_national_holiday"] == 1) | grid["_reg"].eq(1) | grid["_loc"].eq(1)
    ).astype(np.int8)
    grid["is_event"] = grid["ds"].isin(events).astype(np.int8)
    grid["is_workday"] = grid["ds"].isin(workdays).astype(np.int8)
    return grid[
        ["store_nbr", "ds", "is_holiday", "is_national_holiday", "is_event", "is_workday"]
    ]


def build_panel(
    sales: pd.DataFrame, stores: pd.DataFrame, holidays: pd.DataFrame
) -> pd.DataFrame:
    """Complete store x family x date grid from a train-like frame.

    ``sales`` needs ``date, store_nbr, family, onpromotion`` and, for training
    data, ``sales``. Dates missing for every store are marked ``is_closed``.
    """
    s = sales.rename(columns={"date": "ds", "sales": "y"})
    dates = pd.date_range(s["ds"].min(), s["ds"].max(), freq="D")
    present = pd.DatetimeIndex(s["ds"].unique())
    closed = dates.difference(present)

    grid = pd.MultiIndex.from_product(
        [
            np.sort(s["store_nbr"].unique()),
            np.sort(s["family"].unique()),
            dates,
        ],
        names=["store_nbr", "family", "ds"],
    ).to_frame(index=False)
    cols = ["store_nbr", "family", "ds", "onpromotion"] + (["y"] if "y" in s else [])
    panel = grid.merge(s[cols], on=["store_nbr", "family", "ds"], how="left")
    panel["onpromotion"] = panel["onpromotion"].fillna(0).astype(np.int32)
    if "y" in panel:
        panel["y"] = panel["y"].fillna(0.0).astype(np.float64)
    panel["is_closed"] = panel["ds"].isin(closed).astype(np.int8)

    flags = holiday_flags(holidays, stores, dates)
    panel = panel.merge(flags, on=["store_nbr", "ds"], how="left")
    panel["unique_id"] = make_uid(panel["store_nbr"], panel["family"])
    first = ["unique_id", "store_nbr", "family", "ds"]
    panel = panel[first + [c for c in panel.columns if c not in first]]
    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def build_oil(oil: pd.DataFrame) -> pd.DataFrame:
    """Daily oil price series with the raw gaps left as NaN.

    Filling is done later, cutoff by cutoff, so no future value can leak in.
    """
    o = oil.rename(columns={"date": "ds", "dcoilwtico": "oil"})[["ds", "oil"]]
    return o.sort_values("ds").reset_index(drop=True)


def build_and_save(paths: Paths | None = None) -> pd.DataFrame:
    """Read raw files, build the panel and oil frame, save both to data/interim."""
    paths = paths or Paths()
    raw = read_raw(paths.raw)
    panel = build_panel(raw["train"], raw["stores"], raw["holidays_events"])
    paths.interim.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(paths.panel_file, index=False)
    build_oil(raw["oil"]).to_parquet(paths.oil_file, index=False)
    return panel


def load_panel(paths: Paths | None = None) -> pd.DataFrame:
    """Load the saved panel (build it first with ``build_and_save``)."""
    paths = paths or Paths()
    return pd.read_parquet(paths.panel_file)
