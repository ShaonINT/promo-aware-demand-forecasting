"""Phase 5: retrain the chosen model on all data and export files for the app.

The final cutoff is the last training date (2017-08-15). The 16 forecast days
are the competition's test period, whose promotions (``test.csv``) and
holidays are known in advance, exactly like the ``future`` frame in a fold.
Oil is truncated at the cutoff, as in every fold.

Each member model runs on its usual platform and writes
``results/final/<model>/forecast.parquet`` plus a JSON record. The ensemble
averages its members, then the promotion-aware conformal quantiles from
Phase 4 turn each forecast into 80% and 95% ranges.

``export`` writes ``serving/data``: forecasts with ranges, the last 8 weeks of
daily sales per series, and summary metrics. The app only reads these files;
it never runs a model.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from promo_forecast import config
from promo_forecast.config import Paths
from promo_forecast.data.panel import build_panel, read_raw
from promo_forecast.harness import validate_forecast
from promo_forecast.models.base import ID_COLS, KNOWN_FUTURE, ForecastModel
from promo_forecast.results_io import environment_info, git_commit

HISTORY_DAYS = 56  # 8 weeks shown in the app


def final_inputs(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, future, oil) for the final forecast."""
    panel = pd.read_parquet(paths.panel_file)
    cutoff = panel["ds"].max()
    raw = read_raw(paths.raw)
    test = build_panel(raw["test"], raw["stores"], raw["holidays_events"])
    future = test[ID_COLS + KNOWN_FUTURE].reset_index(drop=True)
    expected = pd.date_range(cutoff + pd.Timedelta(days=1), periods=config.HORIZON, freq="D")
    if (
        not future["ds"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
        .equals(pd.Series(expected, name="ds"))
    ):
        raise ValueError("test.csv does not cover the 16 days after the last training date")
    if set(future["unique_id"]) != set(panel["unique_id"]):
        raise ValueError("test.csv series differ from the training panel")
    oil = pd.read_parquet(paths.oil_file)
    oil = oil[oil["ds"] <= cutoff].reset_index(drop=True)
    return panel, future, oil


def run_final(model: ForecastModel, paths: Paths | None = None) -> dict:
    """Fit ``model`` on all data and save its 16-day forecast."""
    paths = paths or Paths()
    train, future, oil = final_inputs(paths)
    t0 = time.perf_counter()
    raw = model.fit_predict(train, future, config.HORIZON, oil=oil if model.uses_oil else None)
    runtime = time.perf_counter() - t0
    preds = validate_forecast(raw, future)
    out = paths.results / "final" / model.name
    out.mkdir(parents=True, exist_ok=True)
    preds[["unique_id", "ds", "yhat"]].to_parquet(out / "forecast.parquet", index=False)
    record = {
        "model": model.name,
        "params": model.params(),
        "cutoff": train["ds"].max().date().isoformat(),
        "forecast_start": future["ds"].min().date().isoformat(),
        "forecast_end": future["ds"].max().date().isoformat(),
        "seed": config.SEED,
        "runtime_seconds": round(runtime, 3),
        "environment": environment_info(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "forecast.json").write_text(json.dumps(record, indent=2, default=str))
    print(f"[final] {model.name}: {len(preds):,} forecasts in {runtime:.1f}s")
    return record


def promo_scenario(models: dict[str, ForecastModel], paths: Paths | None = None) -> pd.DataFrame:
    """Model-implied promotion effect: refit each model and forecast with no promotions.

    Each model is refitted on the final training data and forecasts the 16 days
    twice: with the planned promotions from test.csv, and with ``onpromotion``
    set to 0. The first run must reproduce the saved final forecast, which
    confirms the refit is deterministic. The difference is what the model
    attributes to the promotions (recursive lags carry the effect forward).
    """
    paths = paths or Paths()
    train, future, oil = final_inputs(paths)
    no_promo = future.assign(onpromotion=0)
    frames = []
    for name, model in models.items():
        kw = {"oil": oil if model.uses_oil else None}
        with_p = validate_forecast(model.fit_predict(train, future, config.HORIZON, **kw), future)
        saved = pd.read_parquet(paths.results / "final" / name / "forecast.parquet")
        check = saved.merge(with_p, on=["unique_id", "ds"], suffixes=("_saved", ""))
        if not np.allclose(check["yhat_saved"], check["yhat"], rtol=1e-6, atol=1e-6):
            raise RuntimeError(f"{name}: refit does not reproduce the saved final forecast")
        without = validate_forecast(
            model.fit_predict(train, no_promo, config.HORIZON, **kw), no_promo
        )
        frames.append(
            with_p[["unique_id", "ds", "yhat"]]
            .merge(without[["unique_id", "ds", "yhat"]].rename(columns={"yhat": "yhat_no_promo"}))
            .assign(model=name)
        )
    out = pd.concat(frames, ignore_index=True)
    dest = paths.results / "final" / "promo_scenario.parquet"
    out.to_parquet(dest, index=False)
    print(f"[scenario] {', '.join(models)}: {len(out):,} rows -> {dest}")
    return out


def promo_lift(scenario: pd.DataFrame) -> pd.DataFrame:
    """Mean over models of the forecast with and without promotions, per series-day."""
    g = scenario.groupby(["unique_id", "ds"], as_index=False)[["yhat", "yhat_no_promo"]].mean()
    return g.rename(columns={"yhat": "scenario_with_promo", "yhat_no_promo": "scenario_no_promo"})


def final_members(paths: Paths) -> list[str]:
    """Models whose final forecasts the chosen model needs."""
    sel = json.loads(paths.selection_file.read_text())
    return sel["ensemble_members"] if sel["chosen"] == "ensemble" else [sel["chosen"]]


def chosen_forecast(paths: Paths) -> pd.DataFrame:
    """The chosen model's final forecast (the members' mean for the ensemble)."""
    frames = []
    for m in final_members(paths):
        f = paths.results / "final" / m / "forecast.parquet"
        if not f.exists():
            raise FileNotFoundError(f"Missing final forecast for {m}; run it first")
        frames.append(pd.read_parquet(f))
    return pd.concat(frames).groupby(["unique_id", "ds"], as_index=False)["yhat"].mean()


def add_ranges(fc: pd.DataFrame, quantiles: dict) -> pd.DataFrame:
    """Promotion-aware 80%/95% ranges from the Phase 4 quantiles."""
    q = quantiles["promo_aware"]
    group = np.where(fc["onpromotion"] > 0, "promo", "normal")
    base = np.log1p(fc["yhat"].to_numpy(float))
    out = fc.copy()
    for lv in ("0.80", "0.95"):
        qv = pd.Series(group).map({g: v[lv] for g, v in q.items()}).to_numpy()
        tag = lv[2:]
        out[f"lo{tag}"] = np.maximum(np.expm1(base - qv), 0.0)
        out[f"hi{tag}"] = np.expm1(base + qv)
    return out


def export(paths: Paths | None = None) -> dict:
    """Write serving/data from the final forecasts and saved results."""
    paths = paths or Paths()
    sel = json.loads(paths.selection_file.read_text())
    conf = json.loads((paths.results / "conformal.json").read_text())
    train, future, _ = final_inputs(paths)

    fc = future.merge(chosen_forecast(paths), on=["unique_id", "ds"], how="left")
    if fc["yhat"].isna().any():
        raise ValueError("Final forecast is missing some series or dates")
    fc = add_ranges(fc, conf["quantiles"])
    cols = ["unique_id", "store_nbr", "family", "ds", "onpromotion", "is_holiday"]
    fc = fc[cols + ["yhat", "lo80", "hi80", "lo95", "hi95"]]
    scen_file = paths.results / "final" / "promo_scenario.parquet"
    scen = pd.read_parquet(scen_file)
    fc = fc.merge(promo_lift(scen), on=["unique_id", "ds"], how="left")
    if fc["scenario_no_promo"].isna().any():
        raise ValueError("Promotion scenario is missing some series or dates")

    start = train["ds"].max() - pd.Timedelta(days=HISTORY_DAYS - 1)
    hist = train.loc[
        train["ds"] >= start,
        ["unique_id", "store_nbr", "family", "ds", "y", "onpromotion", "is_closed"],
    ].reset_index(drop=True)

    raw = read_raw(paths.raw)
    stores = raw["stores"][["store_nbr", "city", "state", "type", "cluster"]]

    paths.app_data.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(paths.app_data / "forecast.parquet", index=False)
    hist.to_parquet(paths.app_data / "history.parquet", index=False)
    stores.to_parquet(paths.app_data / "stores.parquet", index=False)
    for name in (
        "leaderboard_selection.csv",
        "holdout.csv",
        "subsets_selection.csv",
        "conformal_holdout.csv",
        "stocking_holdout.csv",
        "promo_within_series_selection.csv",
        "diebold_mariano_selection.csv",
        "tuning_addendum.csv",
    ):
        src = paths.results / "tables" / name
        (paths.app_data / name).write_bytes(src.read_bytes())

    members = {
        m: json.loads((paths.results / "final" / m / "forecast.json").read_text())
        for m in final_members(paths)
    }
    meta = {
        "chosen_model": sel["chosen"],
        "members": list(members),
        "member_platforms": {m: r["environment"]["platform"] for m, r in members.items()},
        "selection_rule": sel["rule_text"],
        "runner_up": sel["runner_up"],
        "cutoff": train["ds"].max().date().isoformat(),
        "forecast_start": fc["ds"].min().date().isoformat(),
        "forecast_end": fc["ds"].max().date().isoformat(),
        "history_days": HISTORY_DAYS,
        "intervals": {
            "method": "split conformal on |log1p error|, promotion-aware",
            "levels": [0.8, 0.95],
            "calibration_folds": conf["calibration_folds"],
            "quantiles": conf["quantiles"]["promo_aware"],
            "pooled_quantiles": conf["quantiles"]["pooled"],
        },
        "promo_scenario": {
            "models": sorted(scen["model"].unique()),
            "method": "refit on all data; forecast again with onpromotion set to 0",
        },
        "n_series": int(fc["unique_id"].nunique()),
        "git_commit": git_commit(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "attribution": config.ATTRIBUTION,
    }
    (paths.app_data / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
