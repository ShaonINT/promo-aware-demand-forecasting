"""Altair charts used by the pages.

Colour carries one job each: grey is observed history, blue is the forecast
and its ranges, orange marks promotion days. Text stays in the theme's ink.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

HISTORY = "#666666"
FORECAST = "#257de0"
PROMO = "#f47230"
NEUTRAL = "#9c9c9c"

AXIS = {"labelFontSize": 12, "titleFontSize": 12, "gridOpacity": 0.4, "domain": False}


def _base(chart: alt.Chart, height: int | alt.Step = 320) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure_axis(**AXIS)
        .configure_view(strokeWidth=0)
        .configure_legend(orient="top", title=None, labelFontSize=12, symbolOpacity=1)
    )


def series_chart(hist: pd.DataFrame, fc: pd.DataFrame, level: str = "80") -> alt.Chart:
    """History, forecast and its range for one store-family, promotion days shaded."""
    h = hist.assign(kind="Actual sales")[["ds", "y", "onpromotion", "kind"]]
    f = fc.assign(kind="Forecast")
    x = alt.X("ds:T", title=None, axis=alt.Axis(format="%d %b", tickCount=10))
    color = alt.Color(
        "kind:N",
        scale=alt.Scale(
            domain=["Actual sales", "Forecast", "Promotion day"], range=[HISTORY, FORECAST, PROMO]
        ),
    )
    days = pd.concat([h[["ds", "onpromotion"]], f[["ds", "onpromotion"]]])
    days = days[days["onpromotion"] > 0].assign(
        start=lambda d: d["ds"] - pd.Timedelta(hours=12),
        end=lambda d: d["ds"] + pd.Timedelta(hours=12),
        kind="Promotion day",
    )
    promo = (
        alt.Chart(days)
        .mark_rect(opacity=0.12)
        .encode(
            x="start:T",
            x2="end:T",
            color=color,
            tooltip=[
                alt.Tooltip("ds:T", title="Promotion day", format="%a %d %b"),
                alt.Tooltip("onpromotion:Q", title="Items on promotion"),
            ],
        )
    )
    band = (
        alt.Chart(f)
        .mark_area(opacity=0.2, color=FORECAST)
        .encode(
            x=x,
            y=alt.Y(f"lo{level}:Q", title="Units sold per day"),
            y2=f"hi{level}:Q",
            tooltip=[
                alt.Tooltip("ds:T", title="Date", format="%a %d %b %Y"),
                alt.Tooltip("yhat:Q", title="Forecast", format=",.1f"),
                alt.Tooltip(f"lo{level}:Q", title=f"{level}% range, low", format=",.1f"),
                alt.Tooltip(f"hi{level}:Q", title=f"{level}% range, high", format=",.1f"),
                alt.Tooltip("onpromotion:Q", title="Items on promotion"),
            ],
        )
    )
    hist_line = (
        alt.Chart(h)
        .mark_line(strokeWidth=2)
        .encode(
            x=x,
            y="y:Q",
            color=color,
            tooltip=[
                alt.Tooltip("ds:T", title="Date", format="%a %d %b %Y"),
                alt.Tooltip("y:Q", title="Actual", format=",.1f"),
                alt.Tooltip("onpromotion:Q", title="Items on promotion"),
            ],
        )
    )
    fc_line = alt.Chart(f).mark_line(strokeWidth=2).encode(x=x, y="yhat:Q", color=color)
    cutoff = (
        alt.Chart(pd.DataFrame({"ds": [f["ds"].min() - pd.Timedelta(hours=12)]}))
        .mark_rule(strokeDash=[4, 4], color=NEUTRAL)
        .encode(x="ds:T")
    )
    return _base(alt.layer(promo, band, hist_line, fc_line, cutoff), 340)


def total_chart(hist_total: pd.DataFrame, fc_total: pd.DataFrame) -> alt.Chart:
    """Daily units across all stores: actuals, then the forecast."""
    df = pd.concat(
        [
            hist_total.assign(kind="Actual sales"),
            fc_total.assign(kind="Forecast"),
        ]
    )
    x = alt.X("ds:T", title=None, axis=alt.Axis(format="%d %b", tickCount=10))
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2)
        .encode(
            x=x,
            y=alt.Y("units:Q", title="Units sold per day, all stores", axis=alt.Axis(format="~s")),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["Actual sales", "Forecast"], range=[HISTORY, FORECAST]),
            ),
            tooltip=[
                alt.Tooltip("ds:T", title="Date", format="%a %d %b %Y"),
                alt.Tooltip("kind:N", title="Series"),
                alt.Tooltip("units:Q", title="Units", format=",.0f"),
            ],
        )
    )
    return _base(line, 300)


def lift_chart(df: pd.DataFrame) -> alt.Chart:
    """Model-implied promotion lift by product family, sorted."""
    bars = (
        alt.Chart(df)
        .mark_bar(color=PROMO, cornerRadiusEnd=4, height=14)
        .encode(
            y=alt.Y("family:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X(
                "lift:Q",
                title="Extra units from promotions, % of no-promotion forecast",
                axis=alt.Axis(format="%"),
            ),
            tooltip=[
                alt.Tooltip("family:N", title="Family"),
                alt.Tooltip("lift:Q", title="Lift", format="+.1%"),
                alt.Tooltip("extra_units:Q", title="Extra units, 16 days", format=",.0f"),
                alt.Tooltip("promo_share:Q", title="Series-days on promotion", format=".0%"),
            ],
        )
    )
    return _base(bars, alt.Step(24))


def leaderboard_chart(df: pd.DataFrame, chosen: str) -> alt.Chart:
    """Mean RMSLE per model on the selection folds, chosen model highlighted."""
    d = df.assign(is_chosen=df["model"] == chosen)
    bars = (
        alt.Chart(d)
        .mark_bar(cornerRadiusEnd=4, height=14)
        .encode(
            y=alt.Y(
                "label:N",
                sort=alt.EncodingSortField("mean_rmsle", order="ascending"),
                title=None,
                axis=alt.Axis(labelLimit=260),
            ),
            x=alt.X("mean_rmsle:Q", title="Mean RMSLE, folds 1-6 (lower is better)"),
            color=alt.condition("datum.is_chosen", alt.value(FORECAST), alt.value(NEUTRAL)),
            tooltip=[
                alt.Tooltip("label:N", title="Model"),
                alt.Tooltip("mean_rmsle:Q", title="Mean RMSLE", format=".4f"),
                alt.Tooltip("std_rmsle:Q", title="Std across folds", format=".4f"),
                alt.Tooltip("mean_promo_wape:Q", title="Promotion-day WAPE", format=".4f"),
                alt.Tooltip("platform:N", title="Ran on"),
            ],
        )
    )
    return _base(bars, alt.Step(24))


def coverage_chart(df: pd.DataFrame) -> alt.Chart:
    """Holdout coverage per range, day type and method; the tick marks the target."""
    d = df[df["day"] != "all"].assign(
        method=lambda x: x["method"].map({"pooled": "Pooled", "promo_aware": "Promotion-aware"}),
        row=lambda x: (
            x["level"].map({0.8: "80% range", 0.95: "95% range"})
            + ", "
            + x["day"].map({"normal": "normal days", "promo": "promotion days"})
        ),
    )
    order = [
        "80% range, normal days",
        "80% range, promotion days",
        "95% range, normal days",
        "95% range, promotion days",
    ]
    y = alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    x = alt.X(
        "coverage:Q",
        title="Share of actual values inside the range",
        axis=alt.Axis(format="%"),
        scale=alt.Scale(domain=[0.7, 1.0], zero=False),
    )
    target = (
        alt.Chart(d.drop_duplicates("row"))
        .mark_tick(color=HISTORY, thickness=2, size=22)
        .encode(
            x=alt.X("level:Q", scale=alt.Scale(domain=[0.7, 1.0])),
            y=y,
            tooltip=[alt.Tooltip("level:Q", title="Target", format=".0%")],
        )
    )
    dots = (
        alt.Chart(d)
        .mark_point(filled=True, size=140, opacity=1)
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "method:N",
                scale=alt.Scale(domain=["Pooled", "Promotion-aware"], range=[NEUTRAL, FORECAST]),
            ),
            tooltip=[
                alt.Tooltip("method:N", title="Method"),
                alt.Tooltip("row:N", title="Range"),
                alt.Tooltip("coverage:Q", title="Coverage", format=".1%"),
                alt.Tooltip("mean_width:Q", title="Mean width, units", format=",.0f"),
            ],
        )
    )
    return _base(alt.layer(target, dots), alt.Step(44))
