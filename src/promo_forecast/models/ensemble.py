"""Simple-average ensemble of models already run, built from saved forecasts.

The members are the top three models on the selection folds (mean RMSLE),
chosen by :func:`top_members`. Because the members are picked on the same
folds the ensemble is then scored on, its selection-fold score is slightly
optimistic; the locked holdout gives it a fair test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from promo_forecast.folds import make_folds
from promo_forecast.models.base import ForecastModel
from promo_forecast.results_io import load_runs, runs_frame


def top_members(results_dir: Path, k: int = 3, exclude: tuple[str, ...] = ("ensemble",)) -> list:
    """The ``k`` models with the lowest mean RMSLE on the selection folds."""
    from promo_forecast.selection import leaderboard  # noqa: PLC0415  (avoid a cycle)

    runs = runs_frame(load_runs(results_dir, "benchmark"))
    board = leaderboard(runs[~runs["model"].isin(exclude)])
    return board["model"].head(k).tolist()


class Ensemble(ForecastModel):
    """Average of members' saved forecasts for the same fold."""

    name = "ensemble"
    model_family = "ensemble"

    def __init__(self, members: list[str], results_dir: Path, last_date) -> None:
        if len(members) < 2:
            raise ValueError("An ensemble needs at least two members")
        self.members = list(members)
        self.results_dir = Path(results_dir)
        self.fold_by_cutoff = {f.cutoff: f.number for f in make_folds(last_date)}

    def params(self):
        return {"members": self.members, "combination": "simple mean"}

    def provenance(self, fold: int, role: str) -> dict:
        """Members' total runtime and platforms: the real cost of this forecast."""
        stage = "holdout" if role == "holdout" else "benchmark"
        platforms, seconds = set(), 0.0
        for m in self.members:
            rec = json.loads((self.results_dir / stage / m / f"fold{fold}.json").read_text())
            platforms.add(rec["environment"]["platform"])
            seconds += rec["runtime_seconds"]
        return {"platform": "+".join(sorted(platforms)), "upstream_runtime_seconds": seconds}

    def fit_predict(self, train, future, horizon, oil=None):
        fold = self.fold_by_cutoff[train["ds"].max()]
        frames = []
        for m in self.members:
            path = self.results_dir / "predictions" / m / f"fold{fold}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"Missing forecasts for member {m!r}, fold {fold}")
            frames.append(pd.read_parquet(path).assign(member=m))
        allp = pd.concat(frames)
        out = allp.groupby(["unique_id", "ds"], as_index=False)["yhat"].mean()
        return future[["unique_id", "ds"]].merge(out, on=["unique_id", "ds"], how="left")
