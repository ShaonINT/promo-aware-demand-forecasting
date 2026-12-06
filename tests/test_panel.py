"""Panel building on a hand-made raw-like dataset with known answers."""

import pandas as pd
import pytest

from promo_forecast.data.panel import build_panel
from promo_forecast.data.validate import demand_class


@pytest.fixture
def raw():
    dates = pd.to_datetime(["2016-12-24", "2016-12-26", "2016-12-27"])  # 25 Dec missing
    train = pd.DataFrame(
        [
            {"date": d, "store_nbr": s, "family": f, "sales": 1.0, "onpromotion": 1}
            for d in dates
            for s in (1, 2)
            for f in ("A", "B")
        ]
    )
    stores = pd.DataFrame(
        {"store_nbr": [1, 2], "city": ["Quito", "Cuenca"], "state": ["Pichincha", "Azuay"]}
    )
    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2016-12-24", "2016-12-26", "2016-12-27", "2016-12-27", "2016-12-26"]
            ),
            "type": ["Holiday", "Holiday", "Holiday", "Transfer", "Event"],
            "locale": ["National", "Local", "Regional", "National", "National"],
            "locale_name": ["Ecuador", "Quito", "Azuay", "Ecuador", "Ecuador"],
            "description": ["n", "l", "r", "t", "e"],
            "transferred": [True, False, False, False, False],
        }
    )
    return train, stores, holidays


def test_grid_is_complete_and_closure_flagged(raw):
    panel = build_panel(*raw)
    assert len(panel) == 2 * 2 * 4  # 4 calendar days incl. 25 Dec
    closed = panel[panel["ds"] == "2016-12-25"]
    assert (closed["is_closed"] == 1).all()
    assert (closed["y"] == 0).all() and (closed["onpromotion"] == 0).all()
    assert panel["y"].sum() == pytest.approx(12.0)


def test_holiday_flags(raw):
    panel = build_panel(*raw)
    flag = panel.groupby(["store_nbr", panel["ds"].dt.strftime("%m-%d")])["is_holiday"].max()
    assert flag[(1, "12-24")] == 0  # national but transferred -> normal day
    assert flag[(1, "12-26")] == 1  # local holiday in Quito (store 1)
    assert flag[(2, "12-26")] == 0  # store 2 is in Cuenca
    assert flag[(2, "12-27")] == 1  # regional holiday in Azuay
    assert flag[(1, "12-27")] == 1  # national Transfer day
    ev = panel.groupby(panel["ds"].dt.strftime("%m-%d"))["is_event"].max()
    assert ev["12-26"] == 1


def test_demand_classes():
    assert demand_class(pd.Series([0.0, 0.0]).to_numpy()) == "all_zero"
    assert demand_class(pd.Series([5.0] * 10).to_numpy()) == "smooth"
    assert demand_class(pd.Series([0, 0, 0, 5.0] * 5).to_numpy()) == "intermittent"
