import pandas as pd
import streamlit as st

import appdata

data = appdata.load()
fc, meta, t = data.forecast, data.meta, data.tables
q_aware = meta["intervals"]["quantiles"]
q_pooled = meta["intervals"]["pooled_quantiles"]

st.title("Inventory")
st.markdown(
    """
A forecast range turns into a stocking rule: stock each line up to the **top of its range** for
the day. The wider the range, the more buffer stock above the forecast, and the fewer shortfalls.
The question is whether the buffer sits where the risk is.
"""
)

level = st.radio(
    "Stock to the top of the",
    ["0.80", "0.95"],
    format_func=lambda v: f"{float(v):.0%} range",
    horizontal=True,
)
lv = float(level)

st.subheader("What this rule did on the unseen holdout")
s = t["stocking_holdout"]
s = s[s["level"] == lv].copy()
s["method"] = s["method"].map(
    {"pooled": "One range for all days", "promo_aware": "Promotion-aware"}
)
s["day"] = s["day"].map({"all": "All days", "normal": "Normal days", "promo": "Promotion days"})
piv = s.pivot_table(
    index="day",
    columns="method",
    values=["service_level", "buffer_units_per_day"],
).reindex(["All days", "Normal days", "Promotion days"])
piv.index.name = None

a = s[(s["day"] == "All days")].set_index("method")
saving = (
    1
    - a.loc["Promotion-aware", "buffer_units_per_day"]
    / a.loc["One range for all days", "buffer_units_per_day"]
)
service_gain = (
    a.loc["Promotion-aware", "service_level"] - a.loc["One range for all days", "service_level"]
)
c1, c2, c3 = st.columns(3)
c1.metric(
    "Buffer stock, promotion-aware",
    appdata.fmt_units(a.loc["Promotion-aware", "buffer_units_per_day"]) + " units/day",
    f"{-saving:+.0%} vs one range",
    delta_color="inverse",
)
c2.metric(
    "Days with no shortfall, promotion-aware",
    f"{a.loc['Promotion-aware', 'service_level']:.1%}",
    f"{service_gain * 100:+.1f} pts vs one range",
)
c3.metric("Units sold that stock covered", f"{a.loc['Promotion-aware', 'fill_rate']:.1%}")

table = pd.DataFrame(
    {
        ("No-shortfall days", "One range"): piv[("service_level", "One range for all days")],
        ("No-shortfall days", "Promotion-aware"): piv[("service_level", "Promotion-aware")],
        ("Buffer units per day", "One range"): piv[
            ("buffer_units_per_day", "One range for all days")
        ],
        ("Buffer units per day", "Promotion-aware"): piv[
            ("buffer_units_per_day", "Promotion-aware")
        ],
    }
)
st.dataframe(
    table.style.format(
        "{:.1%}", subset=[c for c in table.columns if c[0] == "No-shortfall days"]
    ).format("{:,.0f}", subset=[c for c in table.columns if c[0] == "Buffer units per day"]),
    width="stretch",
)
st.caption(
    "Holdout folds 7-8 (32 days, all open store-product lines). A shortfall is a day when "
    "actual sales exceeded the stock level. One pooled range is too narrow on normal days and "
    "too wide on promotion days; calibrating them separately moves buffer from promotion days, "
    "where the forecast is sharper, to normal days, where it is not."
)

st.subheader("Stock levels for the next 16 days")
fam = st.selectbox(
    "Product family",
    sorted(fc["family"].unique()),
    index=sorted(fc["family"].unique()).index("GROCERY I"),
)
f = fc[fc["family"] == fam].copy()
f["stock_aware"] = appdata.upper_bound(f["yhat"], f["onpromotion"], q_aware, level)
f["stock_pooled"] = appdata.upper_bound(f["yhat"], f["onpromotion"], q_pooled, level)
daily = (
    f.groupby("ds")
    .agg(
        forecast=("yhat", "sum"),
        stock_aware=("stock_aware", "sum"),
        stock_pooled=("stock_pooled", "sum"),
        promo_lines=("onpromotion", lambda x: int((x > 0).sum())),
    )
    .reset_index()
)
st.dataframe(
    daily,
    hide_index=True,
    width="stretch",
    column_config={
        "ds": st.column_config.DateColumn("Date", format="ddd D MMM"),
        "forecast": st.column_config.NumberColumn("Forecast, all stores", format="%,.0f"),
        "stock_aware": st.column_config.NumberColumn(
            "Stock level, promotion-aware", format="%,.0f"
        ),
        "stock_pooled": st.column_config.NumberColumn("Stock level, one range", format="%,.0f"),
        "promo_lines": st.column_config.NumberColumn("Stores with a promotion"),
    },
)
st.caption(
    "Stock levels are set per store and day, then added up across stores for display. Each "
    "store's level is the top of its own range; the sum is not a range for the chain total."
)
