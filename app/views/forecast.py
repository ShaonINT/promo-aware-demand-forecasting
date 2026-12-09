import pandas as pd
import streamlit as st

import appdata
import charts

data = appdata.load()
fc, hist, stores = data.forecast, data.history, data.stores

st.title("Forecast explorer")
st.markdown(
    "Pick a store and a product family to see the last eight weeks of sales, the 16-day "
    "forecast, and its range. Shaded days have at least one item in the family on promotion; "
    "large families such as groceries and beverages have some item on promotion almost every day."
)

store_info = stores.set_index("store_nbr")
store_ids = sorted(fc["store_nbr"].unique())
families = sorted(fc["family"].unique())

c1, c2, c3 = st.columns([2, 2, 1])
store = c1.selectbox(
    "Store",
    store_ids,
    index=store_ids.index(44) if 44 in store_ids else 0,
    format_func=lambda s: (
        f"Store {s}: {store_info.loc[s, 'city']}, type {store_info.loc[s, 'type']}"
    ),
)
family = c2.selectbox(
    "Product family", families, index=families.index("POULTRY") if "POULTRY" in families else 0
)
level = c3.radio("Range", ["80", "95"], format_func=lambda v: f"{v}%", horizontal=True)

uid = f"{store}__{family}"
f = fc[fc["unique_id"] == uid].sort_values("ds")
h = hist[(hist["unique_id"] == uid) & (hist["is_closed"] == 0)].sort_values("ds")

if f.empty:
    st.warning("No forecast for this combination.")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Forecast, 16 days", appdata.fmt_units(f["yhat"].sum()) + " units")
last16 = h[h["ds"] > h["ds"].max() - pd.Timedelta(days=16)]["y"].sum()
m2.metric(
    "Previous 16 days, actual",
    appdata.fmt_units(last16) + " units",
    f"{f['yhat'].sum() / last16 - 1:+.0%} forecast vs previous" if last16 > 0 else None,
    delta_color="off",
)
m3.metric("Promotion days ahead", f"{int((f['onpromotion'] > 0).sum())} of 16")

st.altair_chart(charts.series_chart(h, f, level), width="stretch")
cov = data.tables["conformal_holdout"]
cov = cov[(cov["method"] == "promo_aware") & (cov["level"] == int(level) / 100)].set_index("day")
st.caption(
    f"The {level}% range is calibrated on past forecast errors (folds 1-6), separately for "
    "promotion and normal days. On the unseen holdout (folds 7-8) it contained the actual value "
    f"on {cov.loc['normal', 'coverage']:.1%} of normal days and "
    f"{cov.loc['promo', 'coverage']:.1%} of promotion days."
)

with st.expander("Daily numbers"):
    show = f[["ds", "onpromotion", "is_holiday", "yhat", "lo80", "hi80", "lo95", "hi95"]].rename(
        columns={
            "ds": "Date",
            "onpromotion": "Items on promotion",
            "is_holiday": "Holiday",
            "yhat": "Forecast",
            "lo80": "80% low",
            "hi80": "80% high",
            "lo95": "95% low",
            "hi95": "95% high",
        }
    )
    st.dataframe(
        show.style.format(precision=1).format({"Date": "{:%a %d %b}"}),
        hide_index=True,
        width="stretch",
    )

st.download_button(
    "Download the full forecast (all lines, CSV)",
    fc.drop(columns=["scenario_with_promo", "scenario_no_promo"]).to_csv(index=False),
    file_name=f"forecast_{data.meta['forecast_start']}_to_{data.meta['forecast_end']}.csv",
    mime="text/csv",
)
