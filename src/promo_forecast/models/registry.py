"""Name -> model factory, so the CLI and the notebook pick models the same way."""

from __future__ import annotations

from collections.abc import Callable

from promo_forecast.models.base import ForecastModel
from promo_forecast.models.baselines import MovingAverage, Naive, SeasonalNaive
from promo_forecast.models.ml import ml_models
from promo_forecast.models.statistical import statistical_models

MAC_MODELS: dict[str, Callable[[], ForecastModel]] = {
    "naive": Naive,
    "seasonal_naive": SeasonalNaive,
    "moving_average_28": lambda: MovingAverage(28),
    **statistical_models(),
    **ml_models(),
}


def get_models(names: list[str] | None = None) -> list[ForecastModel]:
    """Instantiate models by name; all Mac models when ``names`` is empty."""
    names = names or list(MAC_MODELS)
    unknown = [n for n in names if n not in MAC_MODELS]
    if unknown:
        raise KeyError(f"Unknown models {unknown}; known: {sorted(MAC_MODELS)}")
    return [MAC_MODELS[n]() for n in names]
