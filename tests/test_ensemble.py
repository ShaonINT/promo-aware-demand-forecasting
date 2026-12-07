import numpy as np
import pandas as pd

from promo_forecast.harness import run_model
from promo_forecast.models.baselines import MovingAverage, Naive, SeasonalNaive
from promo_forecast.models.ensemble import Ensemble, top_members


def test_ensemble_is_mean_of_members(panel, folds, tmp_path):
    sel = [f for f in folds if f.role == "selection"]
    for m in (Naive(), SeasonalNaive(), MovingAverage(28)):
        run_model(m, panel, sel, tmp_path, verbose=False)
    members = top_members(tmp_path, k=2)
    assert members[0] == "seasonal_naive"  # exact on the synthetic data
    ens = Ensemble(members, tmp_path, panel["ds"].max())
    run_model(ens, panel, sel, tmp_path, verbose=False)
    got = pd.read_parquet(tmp_path / "predictions" / "ensemble" / "fold1.parquet")
    parts = [
        pd.read_parquet(tmp_path / "predictions" / m / "fold1.parquet")["yhat"] for m in members
    ]
    np.testing.assert_allclose(got["yhat"], np.mean(parts, axis=0))
