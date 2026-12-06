import numpy as np
import pandas as pd
import pytest

from promo_forecast.metrics import bias, mae, rmsle, score_strata, wape


def test_perfect_forecast_scores_zero():
    y = np.array([0.0, 1.0, 5.0, 10.0])
    assert rmsle(y, y) == 0
    assert mae(y, y) == 0
    assert wape(y, y) == 0
    assert bias(y, y) == 0


def test_known_values():
    y = np.array([1.0, 3.0])
    yhat = np.array([1.0, 1.0])
    assert mae(y, yhat) == pytest.approx(1.0)
    assert wape(y, yhat) == pytest.approx(0.5)
    assert bias(y, yhat) == pytest.approx(-0.5)
    expected = np.sqrt(((np.log(2) - np.log(4)) ** 2) / 2)
    assert rmsle(y, yhat) == pytest.approx(expected)


def test_rmsle_matches_log1p_definition():
    y = np.array([0.0, 2.0, 7.0])
    yhat = np.array([e - 1 for e in (np.e, np.e**2, np.e**3)])
    expected = np.sqrt(np.mean((np.array([1, 2, 3]) - np.log1p(y)) ** 2))
    assert rmsle(y, yhat) == pytest.approx(expected)


def test_wape_and_bias_nan_when_no_sales():
    assert np.isnan(wape(np.zeros(3), np.ones(3)))
    assert np.isnan(bias(np.zeros(3), np.ones(3)))


def test_strata_split_on_promotion():
    df = pd.DataFrame(
        {
            "y": [10.0, 10.0, 20.0, 20.0],
            "yhat": [10.0, 10.0, 10.0, 30.0],
            "onpromotion": [0, 0, 3, 1],
            "family": ["A", "B", "A", "B"],
        }
    )
    s = score_strata(df)
    assert s["normal"]["mae"] == 0
    assert s["promo"]["mae"] == pytest.approx(10.0)
    assert s["promo"]["n"] == 2
    assert s["overall"]["n"] == 4
    assert set(s["by_family"]) == {"A", "B"}
    assert s["by_family"]["A"]["mae"] == pytest.approx(5.0)
