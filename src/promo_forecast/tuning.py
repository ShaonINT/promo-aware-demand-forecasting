"""Hyperparameter tuning addendum for the gradient-boosted models.

The headline benchmark uses fixed, untuned settings for every model. This
addendum asks how much tuning would add, without touching the locked
selection:

1. **Search** on folds 1-4 only: Optuna TPE, fixed seed, ``N_TRIALS`` trials,
   objective = mean RMSLE on open days. Trials are saved to
   ``results/tuning/optuna.db`` so an interrupted run resumes (a resumed
   sampler is not bit-for-bit the same as an uninterrupted one; every trial
   is kept in the database).
2. **Inner check** on folds 5-6, which the search never sees. The rule was
   fixed before running: tuned settings are adopted only if their mean RMSLE
   on folds 5-6 beats the defaults.
3. **Report** the adopted models on all folds, including holdout folds 7-8,
   in ``results/tuning/``. These holdout numbers are *not blind*: the holdout
   was already seen in Phase 3. ``results/selection.json`` is not changed.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from promo_forecast import config
from promo_forecast.config import Paths
from promo_forecast.folds import make_folds
from promo_forecast.harness import run_model, split_fold, validate_forecast
from promo_forecast.metrics import rmsle
from promo_forecast.models.ml import MLModel

N_TRIALS = 30
SEARCH_FOLDS = (1, 2, 3, 4)
CHECK_FOLDS = (5, 6)
DEFAULTS = {
    "lightgbm": {
        "n_estimators": 600,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 0.0,
    },
    "xgboost": {
        "n_estimators": 600,
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
}


def make_model(kind: str, params: dict, name: str | None = None) -> MLModel:
    """An ML model with the given estimator settings (same features as the benchmark)."""
    seed = config.SEED
    if kind == "lightgbm":
        est = lambda: lgb.LGBMRegressor(  # noqa: E731
            **params, subsample_freq=1, random_state=seed, verbosity=-1
        )
    elif kind == "xgboost":
        est = lambda: xgb.XGBRegressor(  # noqa: E731
            **params,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=1,
            random_state=seed,
        )
    else:
        raise ValueError(kind)
    m = MLModel(name or kind, est, description=f"{kind} {json.dumps(params, sort_keys=True)}")
    return m


def suggest(trial, kind: str) -> dict:
    """Search space (wide enough to include the defaults)."""
    p = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
    }
    if kind == "lightgbm":
        p["num_leaves"] = trial.suggest_int("num_leaves", 15, 255, log=True)
        p["min_child_samples"] = trial.suggest_int("min_child_samples", 10, 300, log=True)
    else:
        p["max_depth"] = trial.suggest_int("max_depth", 4, 12)
        p["min_child_weight"] = trial.suggest_float("min_child_weight", 0.5, 50.0, log=True)
    return p


def fold_scores(model: MLModel, panel, oil, folds) -> list[float]:
    """RMSLE on open days for each fold (no files written)."""
    out = []
    for f in folds:
        d = split_fold(panel, f, oil)
        pred = validate_forecast(
            model.fit_predict(d.train, d.future, config.HORIZON, d.oil), d.future
        )
        s = d.actuals.merge(pred, on=["unique_id", "ds"])
        s = s[s["is_closed"] == 0]
        out.append(rmsle(s["y"], s["yhat"]))
    return out


def tune(kind: str, panel, oil, n_trials: int = N_TRIALS, storage: str | None = None) -> dict:
    """Search on folds 1-4, then check tuned vs default on folds 5-6."""
    import optuna  # noqa: PLC0415  (optional dependency: uv sync --extra tuning)

    folds = {f.number: f for f in make_folds(panel["ds"].max())}
    search = [folds[k] for k in SEARCH_FOLDS]
    check = [folds[k] for k in CHECK_FOLDS]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Trials are stored in SQLite, so an interrupted search resumes where it stopped.
    study = optuna.create_study(
        study_name=kind,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
    )
    default_search = float(
        np.mean(fold_scores(make_model(kind, DEFAULTS[kind]), panel, oil, search))
    )
    print(f"  {kind} default on search folds: {default_search:.4f}", flush=True)

    def objective(trial):
        t0 = time.perf_counter()
        score = float(
            np.mean(fold_scores(make_model(kind, suggest(trial, kind)), panel, oil, search))
        )
        print(
            f"  {kind} trial {trial.number}: {score:.4f} ({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
        return score

    finished = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(finished) < n_trials:
        study.optimize(objective, n_trials=n_trials - len(finished))
    best = study.best_params
    tuned_check = fold_scores(make_model(kind, best), panel, oil, check)
    default_check = fold_scores(make_model(kind, DEFAULTS[kind]), panel, oil, check)
    adopted = float(np.mean(tuned_check)) < float(np.mean(default_check))
    return {
        "model": kind,
        "n_trials": n_trials,
        "search_folds": list(SEARCH_FOLDS),
        "check_folds": list(CHECK_FOLDS),
        "default_params": DEFAULTS[kind],
        "best_params": best,
        "search_rmsle_default": default_search,
        "search_rmsle_best": study.best_value,
        "check_rmsle_default": float(np.mean(default_check)),
        "check_rmsle_tuned": float(np.mean(tuned_check)),
        "adopted": adopted,
        "trials": [
            {"number": t.number, "value": t.value, "params": t.params, "state": t.state.name}
            for t in study.trials
        ],
    }


def run(paths: Paths | None = None, kinds=("lightgbm", "xgboost"), n_trials: int = N_TRIALS):
    """Tune, apply the adoption rule, and score adopted models on folds 1-8."""
    paths = paths or Paths()
    panel = pd.read_parquet(paths.panel_file)
    oil = pd.read_parquet(paths.oil_file)
    out_dir = paths.results / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "models": {}}
    for kind in kinds:
        res = tune(kind, panel, oil, n_trials, storage=f"sqlite:///{out_dir / 'optuna.db'}")
        (out_dir / f"{kind}_study.json").write_text(json.dumps(res, indent=2))
        summary["models"][kind] = {k: v for k, v in res.items() if k != "trials"}
        print(
            f"{kind}: search {res['search_rmsle_default']:.4f} -> {res['search_rmsle_best']:.4f}; "
            f"check {res['check_rmsle_default']:.4f} -> {res['check_rmsle_tuned']:.4f}; "
            f"adopted={res['adopted']}"
        )

    # Score adopted models on all 8 folds in a separate results tree. Holdout
    # access there is unlocked by a file in that tree only, so the main
    # selection.json is never changed.
    adopted = [k for k, r in summary["models"].items() if r["adopted"]]
    names = [f"{k}_tuned" for k in adopted]
    (out_dir / "selection.json").write_text(
        json.dumps({"holdout_models": names, "note": "tuning addendum; holdout not blind"})
    )
    folds = make_folds(panel["ds"].max())
    for k in adopted:
        m = make_model(k, summary["models"][k]["best_params"], name=f"{k}_tuned")
        m.model_family = "ml"
        run_model(m, panel, folds, out_dir, oil=oil, selection_file=out_dir / "selection.json")
    summary["adopted"] = names
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def addendum_table(paths: Paths | None = None) -> pd.DataFrame:
    """Default vs tuned models and ensembles, per fold group (1-6 and 7-8).

    The tuned ensemble swaps each adopted member for its tuned version. Rows
    for folds 7-8 are labelled not blind: the holdout was seen in Phase 3.
    """
    from promo_forecast.metrics import score  # noqa: PLC0415

    paths = paths or Paths()
    sel = json.loads(paths.selection_file.read_text())
    summary = json.loads((paths.results / "tuning" / "summary.json").read_text())
    adopted = {n.removesuffix("_tuned") for n in summary["adopted"]}
    members = sel["ensemble_members"]
    tuned_members = [f"{m}_tuned" if m in adopted else m for m in members]

    def pred_path(m: str, fold: int):
        base = paths.results / "tuning" if m.endswith("_tuned") else paths.results
        return base / "predictions" / m / f"fold{fold}.parquet"

    panel = pd.read_parquet(paths.panel_file)
    folds = make_folds(panel["ds"].max())
    candidates = {
        **{m: [m] for m in members},
        **{f"{m}_tuned": [f"{m}_tuned"] for m in adopted},
        "ensemble": members,
        "ensemble_tuned": tuned_members,
    }
    rows = []
    for f in folds:
        win = panel[(panel["ds"] >= f.start) & (panel["ds"] <= f.end) & (panel["is_closed"] == 0)]
        for name, parts in candidates.items():
            preds = [pd.read_parquet(pred_path(m, f.number)) for m in parts]
            p = pd.concat(preds).groupby(["unique_id", "ds"], as_index=False)["yhat"].mean()
            s = win.merge(p, on=["unique_id", "ds"])
            promo = s[s["onpromotion"] > 0]
            rows.append(
                {
                    "model": name,
                    "fold": f.number,
                    "folds": "selection 1-6"
                    if f.role == "selection"
                    else "holdout 7-8 (not blind)",
                    **{k: v for k, v in score(s["y"], s["yhat"]).items() if k in ("rmsle", "wape")},
                    "promo_wape": score(promo["y"], promo["yhat"])["wape"],
                }
            )
    t = pd.DataFrame(rows)
    out = (
        t.groupby(["folds", "model"])[["rmsle", "wape", "promo_wape"]]
        .mean()
        .reset_index()
        .sort_values(["folds", "rmsle"], ascending=[False, True])
    )
    tables = paths.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out.to_csv(tables / "tuning_addendum.csv", index=False)
    return out
