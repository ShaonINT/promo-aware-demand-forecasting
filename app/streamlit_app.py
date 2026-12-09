"""Promotion-aware demand forecasting: a read-only Streamlit app.

The app only reads the files in ``app/data`` written by ``promo-forecast export``.
It never trains or runs a model.
"""

from pathlib import Path

import streamlit as st

import appdata

st.set_page_config(
    page_title="Promotion-aware demand forecast",
    page_icon=":material/insights:",
    layout="wide",
)

try:
    data = appdata.load()
except (FileNotFoundError, appdata.DataContractError) as err:
    st.error(f"The app's data files are missing or inconsistent: {err}")
    st.stop()

VIEWS = Path(__file__).parent / "views"
pages = [
    st.Page(VIEWS / "overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page(VIEWS / "forecast.py", title="Forecast explorer", icon=":material/show_chart:"),
    st.Page(VIEWS / "promotions.py", title="Promotions", icon=":material/sell:"),
    st.Page(VIEWS / "inventory.py", title="Inventory", icon=":material/inventory_2:"),
    st.Page(VIEWS / "evidence.py", title="Model evidence", icon=":material/fact_check:"),
    st.Page(VIEWS / "methods.py", title="Methods and limits", icon=":material/menu_book:"),
]

with st.sidebar:
    st.caption(
        f"Forecast {data.meta['forecast_start']} to {data.meta['forecast_end']}, "
        f"trained to {data.meta['cutoff']}. Code `{data.meta['git_commit']}`."
    )
    st.caption(
        "Data: Corporación Favorita, via the Kaggle competition "
        "[Store Sales - Time Series Forecasting]"
        "(https://www.kaggle.com/competitions/store-sales-time-series-forecasting). "
        "Non-commercial, educational use."
    )

st.navigation(pages).run()
