"""The common model interface.

Every model, on the Mac or in Colab, implements ``fit_predict``. The harness
builds its inputs from a fold's cutoff, so a model can only ever see:

- ``train``: rows with ``ds <= cutoff`` (all panel columns, including ``y``)
- ``future``: the forecast window's id, date and known-in-advance columns
  (promotions, holidays, closures), with no ``y``
- ``oil``: daily oil prices up to and including the cutoff, if the model asks
  for it (``uses_oil = True``)

It must return one row per series and forecast date with columns
``unique_id, ds, yhat``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

ID_COLS = ["unique_id", "store_nbr", "family", "ds"]
KNOWN_FUTURE = [
    "onpromotion",
    "is_holiday",
    "is_national_holiday",
    "is_event",
    "is_workday",
    "is_closed",
]


class ForecastModel(ABC):
    """Base class for all models in the benchmark."""

    #: short unique name used in result file names
    name: str = "model"
    #: one of baseline, statistical, ml, deep_learning, foundation, ensemble
    model_family: str = "baseline"
    #: whether the harness should pass the cutoff-truncated oil series
    uses_oil: bool = False

    @abstractmethod
    def fit_predict(
        self,
        train: pd.DataFrame,
        future: pd.DataFrame,
        horizon: int,
        oil: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Fit on ``train`` and forecast every (unique_id, ds) in ``future``."""

    def params(self) -> dict:
        """Hyperparameters worth recording in the results file."""
        return {}

    def provenance(self, fold: int, role: str) -> dict | None:
        """Extra cost and platform for models built from other models' runs.

        Return ``{"platform": str, "upstream_runtime_seconds": float}`` to have
        the harness add the upstream runtime to this run's runtime and record
        the platform(s) the inputs came from. ``None`` for ordinary models.
        """
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
