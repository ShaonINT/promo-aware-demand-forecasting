import numpy as np
import pandas as pd
import pytest

from promo_forecast.conformal import (
    calibrate,
    conformal_quantile,
    evaluate,
    interval_score,
    intervals,
)


def test_quantile_is_finite_sample_order_statistic():
    s = np.arange(1, 10)  # n = 9
    assert conformal_quantile(s, 0.80) == 8  # ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(s, 0.95) == np.inf  # ceil(9.5) = 10 > n


def _data(n, rng, promo_noise=0.6, normal_noise=0.2):
    promo = rng.random(n) < 0.4
    y = rng.gamma(3, 20, n)
    noise = np.where(promo, promo_noise, normal_noise) * rng.standard_normal(n)
    yhat = np.expm1(np.log1p(y) + noise)
    return pd.DataFrame({"y": y, "yhat": yhat, "onpromotion": promo.astype(int)})


def test_coverage_on_exchangeable_data_and_promo_awareness():
    rng = np.random.default_rng(0)
    cal, test = _data(20000, rng), _data(20000, rng)
    q = calibrate(cal)
    assert q["promo_aware"]["promo"]["0.80"] > q["promo_aware"]["normal"]["0.80"]
    ev = evaluate(test, q).set_index(["method", "level", "day"])
    for lv in (0.80, 0.95):
        assert ev.loc[("pooled", lv, "all"), "coverage"] == pytest.approx(lv, abs=0.01)
        for day in ("normal", "promo"):
            assert ev.loc[("promo_aware", lv, day), "coverage"] == pytest.approx(lv, abs=0.015)
    # pooled under-covers the noisier promotion days
    assert ev.loc[("pooled", 0.80, "promo"), "coverage"] < 0.75


def test_intervals_are_nonnegative_and_contain_forecast():
    rng = np.random.default_rng(1)
    d = _data(500, rng)
    iv = intervals(d, calibrate(d), "promo_aware", 0.95)
    assert (iv["lo"] >= 0).all()
    assert ((iv["lo"] <= iv["yhat"] + 1e-9) & (iv["yhat"] <= iv["hi"] + 1e-9)).all()


def test_interval_score_penalises_misses():
    assert interval_score([5], [4], [6], 0.2)[0] == 2
    assert interval_score([10], [4], [6], 0.2)[0] == pytest.approx(2 + 10 * 4)
