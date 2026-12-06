"""Tests that fail if anything for a forecast date uses data after its cutoff."""

import pandas as pd
import pytest

from promo_forecast.features import exog_frame
from promo_forecast.harness import split_fold
from promo_forecast.leakage import LeakageError, assert_no_leak
from promo_forecast.models.registry import MAC_MODELS


def test_future_frame_has_no_target(panel, folds):
    data = split_fold(panel, folds[0])
    assert "y" not in data.future.columns
    assert data.train["ds"].max() == folds[0].cutoff
    assert data.future["ds"].min() == folds[0].start


def test_oil_is_truncated_at_cutoff(panel, oil, folds):
    data = split_fold(panel, folds[0], oil)
    assert data.oil["ds"].max() <= folds[0].cutoff


def test_exog_features_ignore_post_cutoff_data(panel, oil, folds):
    for fold in folds:

        def features(p, o, fold=fold):
            future = split_fold(p, fold).future
            return exog_frame(future, fold.cutoff, o)

        assert_no_leak(features, panel, oil, fold.cutoff)


def test_exog_oil_is_flat_after_cutoff(panel, oil, folds):
    fold = folds[0]
    future = split_fold(panel, fold).future
    f = exog_frame(future, fold.cutoff, oil)
    assert f["oil"].nunique() == 1
    last_known = oil.loc[oil["ds"] <= fold.cutoff, "oil"].iloc[-1]
    assert f["oil"].iloc[0] == pytest.approx(last_known)


@pytest.mark.parametrize("name", sorted(MAC_MODELS))
def test_model_forecasts_ignore_post_cutoff_data(name, panel, oil, folds):
    model = MAC_MODELS[name]()
    for fold in (folds[0], folds[-1]):

        def forecast(p, o, fold=fold):
            data = split_fold(p, fold, o)
            out = model.fit_predict(data.train, data.future, 16, oil=data.oil)
            return out.sort_values(["unique_id", "ds"])[["unique_id", "ds", "yhat"]]

        assert_no_leak(forecast, panel, oil, fold.cutoff)


def test_checker_catches_a_leaky_feature(panel, oil, folds):
    """A feature that peeks at the next day's sales must be caught."""
    fold = folds[0]

    def leaky(p, o):
        nxt = p.sort_values("ds").groupby("unique_id")["y"].shift(-1)
        window = p.assign(next_y=nxt)
        window = window[(window["ds"] >= fold.start) & (window["ds"] <= fold.end)]
        return window[["unique_id", "ds", "next_y"]]

    with pytest.raises(LeakageError):
        assert_no_leak(leaky, panel, oil, fold.cutoff)


def test_checker_catches_future_oil(panel, oil, folds):
    fold = folds[0]

    def leaky(p, o):
        return o[o["ds"] > fold.cutoff].head(5)

    with pytest.raises(LeakageError):
        assert_no_leak(leaky, panel, oil, fold.cutoff)


def test_promotions_in_window_are_allowed(panel, folds):
    """Promotions are known ahead, so the future frame must carry them."""
    data = split_fold(panel, folds[0])
    assert "onpromotion" in data.future.columns
    pd.testing.assert_series_equal(
        data.future["onpromotion"].reset_index(drop=True),
        data.actuals["onpromotion"].reset_index(drop=True),
    )
