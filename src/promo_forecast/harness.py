"""Walk-forward harness: one way to run any model on any fold.

The harness is the only code that slices the panel by cutoff. Models receive
already-cut inputs, so they cannot read anything after the cutoff except the
known-in-advance columns listed in ``models.base.KNOWN_FUTURE``.

Holdout folds are locked: running a model on them requires
``results/selection.json`` to exist and to name that model.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from promo_forecast import config
from promo_forecast.folds import Fold
from promo_forecast.metrics import score_strata
from promo_forecast.models.base import ID_COLS, KNOWN_FUTURE, ForecastModel
from promo_forecast.results_io import environment_info, run_done, run_paths, write_run


class HoldoutLockedError(RuntimeError):
    """Raised when something tries to touch the locked holdout too early."""


@dataclass
class FoldData:
    """Inputs and answers for one fold."""

    train: pd.DataFrame
    future: pd.DataFrame
    actuals: pd.DataFrame
    oil: pd.DataFrame | None


def split_fold(panel: pd.DataFrame, fold: Fold, oil: pd.DataFrame | None = None) -> FoldData:
    """Cut the panel at ``fold.cutoff``.

    ``future`` carries only ids, dates and known-in-advance columns; ``y`` is
    held back in ``actuals`` for scoring. ``oil`` is truncated to the cutoff.
    """
    train = panel[panel["ds"] <= fold.cutoff].reset_index(drop=True)
    window = panel[(panel["ds"] >= fold.start) & (panel["ds"] <= fold.end)]
    future_cols = ID_COLS + [c for c in KNOWN_FUTURE if c in window.columns]
    future = window[future_cols].reset_index(drop=True)
    actuals = window[
        ["unique_id", "ds", "family", "store_nbr", "y", "onpromotion", "is_closed"]
    ].reset_index(drop=True)
    oil_cut = None if oil is None else oil[oil["ds"] <= fold.cutoff].reset_index(drop=True)
    return FoldData(train, future, actuals, oil_cut)


def check_holdout_allowed(model_name: str, folds: list[Fold], selection_file: Path) -> None:
    """Refuse holdout folds unless selection is done and names this model."""
    if not any(f.role == "holdout" for f in folds):
        return
    if not Path(selection_file).exists():
        raise HoldoutLockedError(
            "Holdout folds are locked until results/selection.json exists "
            "(run the selection stage first)."
        )
    allowed = json.loads(Path(selection_file).read_text()).get("holdout_models", [])
    if model_name not in allowed:
        raise HoldoutLockedError(
            f"{model_name!r} is not one of the models selection.json allows on the "
            f"holdout: {allowed}"
        )


def validate_forecast(preds: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Check a model returned exactly one finite forecast per (series, date).

    Returns the forecasts aligned to ``future`` with negatives clipped to 0.
    """
    missing_cols = {"unique_id", "ds", "yhat"} - set(preds.columns)
    if missing_cols:
        raise ValueError(f"Forecast is missing columns: {sorted(missing_cols)}")
    if preds.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Forecast has duplicate (unique_id, ds) rows")
    keys = future[["unique_id", "ds"]]
    merged = keys.merge(preds[["unique_id", "ds", "yhat"]], on=["unique_id", "ds"], how="left")
    if len(preds) != len(keys) or merged["yhat"].isna().any():
        raise ValueError(
            f"Forecast covers {merged['yhat'].notna().sum()} of {len(keys)} required points"
        )
    if not np.isfinite(merged["yhat"].to_numpy()).all():
        raise ValueError("Forecast contains non-finite values")
    merged["yhat"] = merged["yhat"].clip(lower=0.0)
    return merged


def _provenance_fields(model: ForecastModel, fold: Fold, runtime: float, env: dict) -> dict:
    """Overrides for models built from other runs (see ``ForecastModel.provenance``)."""
    prov = model.provenance(fold.number, fold.role)
    if not prov:
        return {}
    return {
        "own_runtime_seconds": round(runtime, 3),
        "runtime_seconds": round(runtime + prov["upstream_runtime_seconds"], 3),
        "environment": {**env, "platform": prov["platform"], "run_platform": env["platform"]},
    }


def run_model(
    model: ForecastModel,
    panel: pd.DataFrame,
    folds: list[Fold],
    results_dir: Path,
    oil: pd.DataFrame | None = None,
    selection_file: Path | None = None,
    overwrite: bool = False,
    subset: str | None = None,
    seed: int = config.SEED,
    verbose: bool = True,
) -> list[dict]:
    """Run ``model`` on each fold, score it and write results.

    Runs that already have both result files are skipped (resume after a
    dropped session) unless ``overwrite`` is set. ``subset`` documents a run
    on fewer series than the full panel.
    """
    results_dir = Path(results_dir)
    selection_file = selection_file or results_dir / "selection.json"
    check_holdout_allowed(model.name, folds, selection_file)
    env = environment_info()
    records = []
    for fold in folds:
        json_path, pred_path = run_paths(results_dir, model.name, fold.number, fold.role)
        if run_done(json_path, pred_path) and not overwrite:
            if verbose:
                print(f"[skip] {model.name} fold {fold.number}: already done")
            records.append(json.loads(json_path.read_text()))
            continue
        np.random.seed(seed)  # noqa: NPY002  (global RNG for libraries that use it)
        data = split_fold(panel, fold, oil if model.uses_oil else None)
        t0 = time.perf_counter()
        raw = model.fit_predict(data.train, data.future, config.HORIZON, oil=data.oil)
        runtime = time.perf_counter() - t0
        n_negative = int((raw["yhat"] < 0).sum()) if "yhat" in raw else 0
        preds = validate_forecast(raw, data.future)

        scored = data.actuals.merge(preds, on=["unique_id", "ds"], how="left")
        scored = scored[scored["is_closed"] == 0]
        record = {
            "model": model.name,
            "model_family": model.model_family,
            "params": model.params(),
            "fold": fold.number,
            "role": fold.role,
            "cutoff": fold.cutoff.date().isoformat(),
            "start": fold.start.date().isoformat(),
            "end": fold.end.date().isoformat(),
            "horizon": config.HORIZON,
            "n_series": int(data.future["unique_id"].nunique()),
            "subset": subset,
            "seed": seed,
            "runtime_seconds": round(runtime, 3),
            "n_negative_clipped": n_negative,
            "environment": env,
            **_provenance_fields(model, fold, runtime, env),
            "predictions_file": str(pred_path.relative_to(results_dir)),
            "metrics": score_strata(scored),
        }
        record = write_run(record, preds, json_path, pred_path)
        records.append(record)
        if verbose:
            m = record["metrics"]["overall"]
            print(
                f"[done] {model.name} fold {fold.number}: rmsle={m['rmsle']:.4f} "
                f"wape={m['wape']:.4f} in {runtime:.1f}s"
            )
    return records
