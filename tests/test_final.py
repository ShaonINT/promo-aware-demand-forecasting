import numpy as np
import pandas as pd
import pytest

from promo_forecast.final import add_ranges

Q = {
    "promo_aware": {
        "normal": {"n": 10, "0.80": 0.5, "0.95": 1.0},
        "promo": {"n": 10, "0.80": 0.3, "0.95": 0.6},
    }
}


def test_ranges_use_the_day_type_quantile():
    fc = pd.DataFrame({"yhat": [99.0, 99.0, 0.0], "onpromotion": [0, 3, 0]})
    out = add_ranges(fc, Q)
    assert out.loc[0, "hi80"] == pytest.approx(np.expm1(np.log(100) + 0.5))
    assert out.loc[1, "hi80"] == pytest.approx(np.expm1(np.log(100) + 0.3))
    assert out.loc[1, "lo95"] == pytest.approx(np.expm1(np.log(100) - 0.6))
    assert out.loc[2, "lo80"] == 0.0  # clipped at zero
    nested = (out["lo95"] <= out["lo80"]) & (out["lo80"] <= out["yhat"])
    assert (nested & (out["yhat"] <= out["hi80"]) & (out["hi80"] <= out["hi95"])).all()
