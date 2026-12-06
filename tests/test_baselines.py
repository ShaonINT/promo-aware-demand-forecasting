"""Baselines on synthetic series with known answers."""

import numpy as np
import pytest

from promo_forecast.harness import split_fold
from promo_forecast.models.baselines import MovingAverage, Naive, SeasonalNaive


def _forecast(model, panel, fold):
    data = split_fold(panel, fold)
    out = model.fit_predict(data.train, data.future, 16)
    return out.merge(data.actuals, on=["unique_id", "ds"])


def test_seasonal_naive_is_exact_on_weekly_pattern(panel, folds):
    for fold in folds:
        out = _forecast(SeasonalNaive(), panel, fold)
        np.testing.assert_allclose(out["yhat"], out["y"])


def test_naive_repeats_last_value(panel, folds):
    fold = folds[0]
    out = _forecast(Naive(), panel, fold)
    last = panel[panel["ds"] == fold.cutoff].set_index("unique_id")["y"]
    np.testing.assert_allclose(out["yhat"], out["unique_id"].map(last))
    const = out[out["unique_id"].str.endswith("CONST")]
    np.testing.assert_allclose(const["yhat"], const["y"])


def test_moving_average_on_weekly_pattern_is_weekly_mean(panel, folds):
    out = _forecast(MovingAverage(28), panel, folds[0])
    weekly = out[out["unique_id"] == "1__WEEKLY"]
    # 28 days = 4 full weeks of 10 + 2 * (0..6): mean 16
    assert weekly["yhat"].unique() == pytest.approx([16.0])
    zero = out[out["unique_id"] == "2__ZERO"]
    assert (zero["yhat"] == 0).all()
