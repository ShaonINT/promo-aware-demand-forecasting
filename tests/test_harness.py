import json

import pandas as pd
import pytest

from promo_forecast.harness import HoldoutLockedError, run_model, validate_forecast
from promo_forecast.models.base import ForecastModel
from promo_forecast.models.baselines import SeasonalNaive
from promo_forecast.results_io import load_runs, runs_frame


def test_run_model_writes_results_and_resumes(panel, folds, tmp_path):
    sel = [f for f in folds if f.role == "selection"][:2]
    recs = run_model(SeasonalNaive(), panel, sel, tmp_path, verbose=False)
    assert len(recs) == 2
    assert recs[0]["metrics"]["overall"]["rmsle"] == pytest.approx(0.0)
    assert (tmp_path / "benchmark" / "seasonal_naive" / "fold1.json").exists()
    preds = pd.read_parquet(tmp_path / "predictions" / "seasonal_naive" / "fold1.parquet")
    assert len(preds) == 4 * 16
    # second call resumes instead of recomputing
    first_created = recs[0]["created_at"]
    again = run_model(SeasonalNaive(), panel, sel, tmp_path, verbose=False)
    assert again[0]["created_at"] == first_created
    frame = runs_frame(load_runs(tmp_path))
    assert set(frame["fold"]) == {1, 2}
    assert {"overall_rmsle", "promo_wape", "platform"} <= set(frame.columns)


def test_holdout_locked_without_selection(panel, folds, tmp_path):
    hold = [f for f in folds if f.role == "holdout"]
    with pytest.raises(HoldoutLockedError):
        run_model(SeasonalNaive(), panel, hold, tmp_path, verbose=False)


def test_holdout_only_for_models_named_in_selection(panel, folds, tmp_path):
    hold = [f for f in folds if f.role == "holdout"]
    (tmp_path / "selection.json").write_text(json.dumps({"holdout_models": ["naive"]}))
    with pytest.raises(HoldoutLockedError):
        run_model(SeasonalNaive(), panel, hold, tmp_path, verbose=False)
    (tmp_path / "selection.json").write_text(json.dumps({"holdout_models": ["seasonal_naive"]}))
    recs = run_model(SeasonalNaive(), panel, hold, tmp_path, verbose=False)
    assert (tmp_path / "holdout" / "seasonal_naive" / "fold8.json").exists()
    assert recs[-1]["role"] == "holdout"


def test_validate_forecast_rejects_missing_and_clips_negative():
    future = pd.DataFrame(
        {"unique_id": ["a", "a"], "ds": pd.to_datetime(["2020-01-01", "2020-01-02"])}
    )
    with pytest.raises(ValueError):
        validate_forecast(future.head(1).assign(yhat=1.0), future)
    out = validate_forecast(future.assign(yhat=[-1.0, 2.0]), future)
    assert out["yhat"].tolist() == [0.0, 2.0]


class _Broken(ForecastModel):
    name = "broken"

    def fit_predict(self, train, future, horizon, oil=None):
        return future[["unique_id", "ds"]].assign(yhat=float("nan"))


def test_harness_rejects_nan_forecasts(panel, folds, tmp_path):
    with pytest.raises(ValueError):
        run_model(_Broken(), panel, folds[:1], tmp_path, verbose=False)
