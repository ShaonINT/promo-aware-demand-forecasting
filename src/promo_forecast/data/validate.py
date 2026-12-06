"""Validate the raw Kaggle files and write ``docs/data_notes.md``.

Every number in the notes comes from ``validate_raw``; nothing is typed by
hand. The checks cover schema, date coverage, duplicates, store closures,
store openings, zero-sales series and intermittent demand.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from promo_forecast.config import ATTRIBUTION, Paths
from promo_forecast.data.panel import build_panel, read_raw

EXPECTED_COLUMNS = {
    "train": ["id", "date", "store_nbr", "family", "sales", "onpromotion"],
    "test": ["id", "date", "store_nbr", "family", "onpromotion"],
    "stores": ["store_nbr", "city", "state", "type", "cluster"],
    "oil": ["date", "dcoilwtico"],
    "holidays_events": ["date", "type", "locale", "locale_name", "description", "transferred"],
    "transactions": ["date", "store_nbr", "transactions"],
}

# Syntetos-Boylan classification thresholds
ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def demand_class(y: np.ndarray) -> str:
    """Syntetos-Boylan demand class of one series: smooth, erratic,
    intermittent, lumpy, or all_zero."""
    nz = y[y > 0]
    if len(nz) == 0:
        return "all_zero"
    adi = len(y) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0.0
    if adi < ADI_CUTOFF:
        return "smooth" if cv2 < CV2_CUTOFF else "erratic"
    return "intermittent" if cv2 < CV2_CUTOFF else "lumpy"


def validate_raw(raw: dict[str, pd.DataFrame]) -> dict:
    """Run all checks and return a JSON-serialisable summary."""
    train, test = raw["train"], raw["test"]
    s: dict = {}

    s["schema"] = {
        name: {
            "rows": int(len(df)),
            "columns_ok": list(df.columns) == EXPECTED_COLUMNS[name],
            "columns": list(df.columns),
        }
        for name, df in raw.items()
    }

    dates = pd.DatetimeIndex(train["date"].unique()).sort_values()
    full = pd.date_range(dates.min(), dates.max(), freq="D")
    missing = full.difference(dates)
    n_stores, n_fam = train["store_nbr"].nunique(), train["family"].nunique()
    s["train"] = {
        "first_date": dates.min().date().isoformat(),
        "last_date": dates.max().date().isoformat(),
        "n_days_in_range": int(len(full)),
        "n_days_present": int(len(dates)),
        "missing_dates": [d.date().isoformat() for d in missing],
        "n_stores": int(n_stores),
        "n_families": int(n_fam),
        "n_series": int(train.groupby(["store_nbr", "family"]).ngroups),
        "rows_expected_if_complete": int(n_stores * n_fam * len(dates)),
        "duplicate_keys": int(train.duplicated(["date", "store_nbr", "family"]).sum()),
        "duplicate_ids": int(train["id"].duplicated().sum()),
        "null_cells": int(train.isna().sum().sum()),
        "negative_sales": int((train["sales"] < 0).sum()),
        "share_zero_sales_rows": float((train["sales"] == 0).mean()),
        "share_fractional_sales_rows": float((train["sales"] % 1 != 0).mean()),
        "share_promo_rows": float((train["onpromotion"] > 0).mean()),
        "first_date_with_any_promo": train.loc[train["onpromotion"] > 0, "date"]
        .min()
        .date()
        .isoformat(),
    }
    frac_fams = (
        train.assign(frac=train["sales"] % 1 != 0)
        .groupby("family")["frac"]
        .mean()
        .loc[lambda x: x > 0.01]
    )
    s["train"]["families_with_fractional_sales"] = sorted(frac_fams.index.tolist())

    # Days when (almost) every store sold nothing: holidays such as 1 January
    daily = train.groupby(["date", "store_nbr"])["sales"].sum().reset_index()
    closed_share = daily.assign(z=daily["sales"] == 0).groupby("date")["z"].mean()
    s["near_closure_days"] = {
        d.date().isoformat(): round(float(v), 3)
        for d, v in closed_share[closed_share >= 0.5].items()
    }

    # Store openings: first day with any sales
    first_sale = daily[daily["sales"] > 0].groupby("store_nbr")["date"].min()
    late = first_sale[first_sale > dates.min() + pd.Timedelta(days=30)].sort_values()
    s["late_opening_stores"] = {int(k): v.date().isoformat() for k, v in late.items()}
    recent_cut = dates.max() - pd.Timedelta(days=365)
    s["recent_openings"] = {
        int(k): v.date().isoformat() for k, v in late.items() if v > recent_cut
    }

    # Long all-zero stretches for a whole store after it opened (temporary closures)
    gaps = {}
    for store, g in daily.groupby("store_nbr"):
        g = g.sort_values("date")
        g = g[g["date"] >= first_sale.get(store, g["date"].min())]
        z = (g["sales"] == 0).to_numpy()
        run, best, best_end = 0, 0, None
        for i, flag in enumerate(z):
            run = run + 1 if flag else 0
            if run > best:
                best, best_end = run, g["date"].iloc[i]
        if best >= 7:
            gaps[int(store)] = {
                "days": int(best),
                "ends": best_end.date().isoformat(),
            }
    s["store_zero_stretches_7d_plus"] = gaps

    # Per-series zero shares and demand classes over the last 365 days
    recent = train[train["date"] > dates.max() - pd.Timedelta(days=365)]
    series = recent.groupby(["store_nbr", "family"])["sales"]
    classes = series.apply(lambda x: demand_class(x.to_numpy()))
    zero_share = series.apply(lambda x: float((x == 0).mean()))
    all_zero_ever = train.groupby(["store_nbr", "family"])["sales"].sum().eq(0)
    s["series"] = {
        "window": "last 365 days of train",
        "demand_class_counts": {k: int(v) for k, v in classes.value_counts().items()},
        "all_zero_in_window": int((classes == "all_zero").sum()),
        "all_zero_whole_history": int(all_zero_ever.sum()),
        "zero_share_over_50pct": int((zero_share > 0.5).sum()),
        "zero_share_quantiles": {
            q: round(float(zero_share.quantile(q)), 3) for q in (0.25, 0.5, 0.75, 0.9)
        },
        "all_zero_families": classes[classes == "all_zero"]
        .reset_index()["family"]
        .value_counts()
        .to_dict(),
    }

    tdates = pd.DatetimeIndex(test["date"].unique()).sort_values()
    s["test"] = {
        "first_date": tdates.min().date().isoformat(),
        "last_date": tdates.max().date().isoformat(),
        "n_days": int(len(tdates)),
        "rows": int(len(test)),
        "rows_expected": int(n_stores * n_fam * len(tdates)),
        "starts_day_after_train": bool(tdates.min() == dates.max() + pd.Timedelta(days=1)),
        "share_promo_rows": float((test["onpromotion"] > 0).mean()),
    }

    oil = raw["oil"]
    odates = pd.DatetimeIndex(oil["date"])
    s["oil"] = {
        "first_date": odates.min().date().isoformat(),
        "last_date": odates.max().date().isoformat(),
        "rows": int(len(oil)),
        "missing_prices": int(oil["dcoilwtico"].isna().sum()),
        "calendar_days_absent": int(
            len(pd.date_range(odates.min(), odates.max()).difference(odates))
        ),
    }
    tr = raw["transactions"]
    s["transactions"] = {
        "first_date": tr["date"].min().date().isoformat(),
        "last_date": tr["date"].max().date().isoformat(),
        "rows": int(len(tr)),
        "rows_if_complete": int(tr["store_nbr"].nunique() * tr["date"].nunique()),
    }
    h = raw["holidays_events"]
    s["holidays"] = {
        "first_date": h["date"].min().date().isoformat(),
        "last_date": h["date"].max().date().isoformat(),
        "rows": int(len(h)),
        "by_type": {k: int(v) for k, v in h["type"].value_counts().items()},
        "by_locale": {k: int(v) for k, v in h["locale"].value_counts().items()},
        "transferred": int(h["transferred"].sum()),
        "duplicate_date_locale_rows": int(h.duplicated(["date", "locale_name"]).sum()),
    }
    return s


def check_panel(panel: pd.DataFrame, summary: dict) -> dict:
    """Sanity checks on the built panel; adds a 'panel' block to the summary."""
    n_series = panel["unique_id"].nunique()
    n_days = panel["ds"].nunique()
    out = {
        "rows": int(len(panel)),
        "n_series": int(n_series),
        "n_days": int(n_days),
        "complete_grid": bool(len(panel) == n_series * n_days),
        "closed_days": sorted(
            panel.loc[panel["is_closed"] == 1, "ds"].dt.date.astype(str).unique().tolist()
        ),
        "holiday_store_days_share": float(panel["is_holiday"].mean()),
        "sales_total_matches_raw": None,
    }
    summary["panel"] = out
    return out


def write_notes(summary: dict, path: Path) -> None:
    """Render the summary as docs/data_notes.md."""
    t, se, te = summary["train"], summary["series"], summary["test"]
    p = summary.get("panel", {})
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    schema_rows = "\n".join(
        f"| {k}.csv | {v['rows']:,} | {'yes' if v['columns_ok'] else 'NO'} |"
        for k, v in summary["schema"].items()
    )
    near = summary["near_closure_days"]
    near_rows = "\n".join(f"| {d} | {pct(v)} |" for d, v in near.items())
    late_rows = "\n".join(f"| {k} | {v} |" for k, v in summary["late_opening_stores"].items())
    gap_rows = "\n".join(
        f"| {k} | {v['days']} | {v['ends']} |"
        for k, v in summary["store_zero_stretches_7d_plus"].items()
    )
    rec = summary["recent_openings"]
    recent_txt = (
        "Opened within the last year of training, so their history is short in "
        "the walk-forward folds and they have no sales at all in folds whose "
        "window ends before the opening: "
        + ", ".join(f"store {k} (first sale {v})" for k, v in rec.items())
        + ". Their pre-opening zeros are kept as data but called out in results."
        if rec
        else "No store opened within the last year of training."
    )
    cls_rows = "\n".join(f"| {k} | {v:,} |" for k, v in se["demand_class_counts"].items())
    zfam = ", ".join(f"{k} ({v})" for k, v in se["all_zero_families"].items()) or "none"
    q = se["zero_share_quantiles"]
    oil, tr, hol = summary["oil"], summary["transactions"], summary["holidays"]

    text = f"""# Data notes

Generated by `promo-forecast validate` from the raw Kaggle files. Do not edit by
hand; rerun the command instead.

{ATTRIBUTION}

## Files and schema

| File | Rows | Columns as expected |
| --- | --- | --- |
{schema_rows}

## Training data coverage

- Dates: {t['first_date']} to {t['last_date']}, {t['n_days_in_range']:,} calendar days,
  {t['n_days_present']:,} present.
- Missing dates (no rows for any store): {', '.join(t['missing_dates']) or 'none'}.
  These are store closures; the panel fills them with zero sales and flags
  them `is_closed`.
- {t['n_stores']} stores x {t['n_families']} families = {t['n_series']:,} series.
- Rows: {summary['schema']['train']['rows']:,}; a complete grid over the present
  dates would have {t['rows_expected_if_complete']:,}.
- Duplicate (date, store, family) keys: {t['duplicate_keys']}; duplicate ids:
  {t['duplicate_ids']}; empty cells: {t['null_cells']}; negative sales:
  {t['negative_sales']}.
- {pct(t['share_zero_sales_rows'])} of rows have zero sales.
- {pct(t['share_fractional_sales_rows'])} of rows have fractional sales (sold by
  weight). Families with more than 1% fractional rows:
  {', '.join(t['families_with_fractional_sales'])}.
- {pct(t['share_promo_rows'])} of rows have at least one item on promotion. The
  first non-zero promotion count appears on {t['first_date_with_any_promo']};
  before that `onpromotion` is always 0, so early zeros mean "not recorded"
  as much as "no promotion".

## Closures and openings

Days when at least half of all stores sold nothing (share of stores with zero
sales):

| Date | Stores with zero sales |
| --- | --- |
{near_rows}

Stores whose first sale came more than 30 days after the start of the data
(they opened later; earlier zeros are pre-opening, not demand):

| Store | First sale |
| --- | --- |
{late_rows}

{recent_txt}

Stores with 7 or more consecutive zero-sales days after opening (temporary
closures or refits):

| Store | Longest zero stretch (days) | Ending on |
| --- | --- | --- |
{gap_rows}

## Zero-sales and intermittent series

Over the {se['window']}, using the Syntetos-Boylan classes (ADI cut-off
{ADI_CUTOFF}, CV-squared cut-off {CV2_CUTOFF}):

| Demand class | Series |
| --- | --- |
{cls_rows}

- {se['all_zero_in_window']} series sold nothing in that window;
  {se['all_zero_whole_history']} sold nothing in the whole history.
  By family: {zfam}.
- {se['zero_share_over_50pct']} series have zero sales on more than half of
  those days.
- Share of zero days per series: 25th percentile {q[0.25]}, median {q[0.5]},
  75th percentile {q[0.75]}, 90th percentile {q[0.9]}.

All-zero series are kept in the benchmark (the competition scores them too),
and results are also reported on the intermittent and lumpy subset.

## Test file (the real future)

- Dates: {te['first_date']} to {te['last_date']} ({te['n_days']} days); starts the
  day after training ends: {te['starts_day_after_train']}.
- Rows: {te['rows']:,} (expected {te['rows_expected']:,}).
- {pct(te['share_promo_rows'])} of rows have a promotion. These promotion counts
  are known in advance and feed the final forecast.

## Oil, transactions and holidays

- Oil: {oil['first_date']} to {oil['last_date']}, {oil['rows']:,} rows, {oil['missing_prices']}
  missing prices, {oil['calendar_days_absent']} calendar days absent (weekends and
  market holidays). Only prices on or before each cutoff are used, held flat
  over the forecast window.
- Transactions: {tr['first_date']} to {tr['last_date']}, {tr['rows']:,} rows versus
  {tr['rows_if_complete']:,} for a complete store x day grid. Not used as a
  feature: they are only known after the day ends and largely restate lagged
  sales.
- Holidays and events: {hol['first_date']} to {hol['last_date']}, {hol['rows']} rows;
  {hol['transferred']} transferred (treated as normal days, with the matching
  `Transfer` row as the day off). Types: {hol['by_type']}. Locales:
  {hol['by_locale']}.

## Panel

- {p.get('rows', 0):,} rows = {p.get('n_series', 0):,} series x {p.get('n_days', 0):,} days;
  complete grid: {p.get('complete_grid')}.
- Total sales match the raw file: {p.get('sales_total_matches_raw')}.
- Closed days flagged: {', '.join(p.get('closed_days', [])) or 'none'}.
- {pct(p.get('holiday_store_days_share', 0))} of store-days are holidays for that
  store (national, or regional/local matching the store's state or city).
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def run(paths: Paths | None = None) -> dict:
    """Validate raw data, build the panel checks and write notes and JSON."""
    paths = paths or Paths()
    raw = read_raw(paths.raw)
    summary = validate_raw(raw)
    panel = build_panel(raw["train"], raw["stores"], raw["holidays_events"])
    check_panel(panel, summary)
    summary["panel"]["sales_total_matches_raw"] = bool(
        np.isclose(panel["y"].sum(), raw["train"]["sales"].sum())
    )
    write_notes(summary, paths.docs / "data_notes.md")
    out = paths.results / "data_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str))
    return summary
