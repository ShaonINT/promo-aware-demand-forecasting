"""Tests for the read-only Streamlit app in app/."""

from __future__ import annotations

import re
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

import appdata  # noqa: E402

PAGES = {
    "forecast.py": "Forecast explorer",
    "promotions.py": "Promotions",
    "inventory.py": "Inventory",
    "evidence.py": "Model evidence",
    "methods.py": "Methods and limits",
}


@pytest.fixture(scope="module")
def data() -> appdata.AppData:
    return appdata.load.__wrapped__(str(APP / "data"))


def test_exported_data_meets_the_contract(data):
    appdata.check_contract(data)  # raises on failure
    assert data.meta["n_series"] == data.forecast["unique_id"].nunique()


@pytest.mark.parametrize(
    "breaks",
    [
        lambda d: replace(d, forecast=d.forecast.drop(columns=["hi95"])),
        lambda d: replace(d, forecast=d.forecast.iloc[:-1]),
        lambda d: replace(d, forecast=d.forecast.assign(hi80=d.forecast["hi95"] + 1)),
        lambda d: replace(d, history=d.history.assign(ds=d.history["ds"] + pd.Timedelta(days=60))),
    ],
    ids=["missing-column", "missing-row", "ranges-not-nested", "history-overlaps"],
)
def test_contract_rejects_broken_data(data, breaks):
    with pytest.raises(appdata.DataContractError):
        appdata.check_contract(breaks(data))


def test_app_ranges_match_the_pipeline(data):
    """The app's stock levels use the same formula as the exported ranges."""
    fc = data.forecast
    q = data.meta["intervals"]["quantiles"]
    for lv, col in (("0.80", "hi80"), ("0.95", "hi95")):
        hi = appdata.upper_bound(fc["yhat"], fc["onpromotion"], q, lv)
        np.testing.assert_allclose(hi, fc[col], rtol=1e-9)


def test_app_never_imports_the_forecasting_package():
    """The deployed app only reads files: no model code, no training libraries."""
    banned = re.compile(r"^\s*(from|import)\s+(promo_forecast|lightgbm|xgboost|mlforecast|torch)")
    for f in APP.rglob("*.py"):
        assert not any(banned.match(line) for line in f.read_text().splitlines()), f


def test_app_requirements_match_the_lock():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"]}
    for line in (APP / "requirements.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==")
            assert locked[name] == version, f"{name}: requirements {version}, lock {locked[name]}"


def _run(page: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    at.run()
    if page:
        at.switch_page(str(APP / "views" / page))
        at.run()
    return at


def test_overview_renders():
    at = _run()
    assert not at.exception
    assert at.title[0].value == "Promotion-aware demand forecast"
    assert len(at.metric) == 4


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = _run(page)
    assert not at.exception, at.exception
    assert at.title[0].value == PAGES[page]


def test_forecast_explorer_reacts_to_inputs():
    at = _run("forecast.py")
    at.selectbox[0].select(1).run()
    at.selectbox[1].select("BEVERAGES").run()
    at.radio[0].set_value("95").run()
    assert not at.exception
