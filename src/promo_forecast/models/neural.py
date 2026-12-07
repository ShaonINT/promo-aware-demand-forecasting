"""Deep learning (neuralforecast) and foundation (Chronos-Bolt) models.

These run in Google Colab on a GPU. Their packages (torch, neuralforecast,
chronos-forecasting) are imported lazily, so the Mac environment never needs
them; importing this module on the Mac is safe.

Deep learning models are global, trained on ``log1p(sales)`` of the last
``window_days`` days, with promotions, holiday flags and calendar columns as
known future inputs. Chronos-Bolt is zero-shot: it sees only each series' own
history (also ``log1p``) and no covariates; its median forecast is used.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import pandas as pd

from promo_forecast import config
from promo_forecast.features import exog_frame
from promo_forecast.models.base import ForecastModel

FUTURE_EXOG = [
    "log_onpromotion",
    "is_holiday",
    "is_national_holiday",
    "is_event",
    "is_workday",
    "is_closed",
    "dayofweek",
    "dayofmonth",
    "month",
    "is_payday",
]


def _exog(rows: pd.DataFrame, cutoff) -> pd.DataFrame:
    ex = exog_frame(rows, cutoff, oil=None)
    ex["log_onpromotion"] = np.log1p(ex["onpromotion"])
    return ex[["unique_id", "ds", *FUTURE_EXOG]].astype({c: "float32" for c in FUTURE_EXOG})


class NeuralModel(ForecastModel):
    """A neuralforecast model with promotions as a known future input."""

    model_family = "deep_learning"

    def __init__(
        self,
        name: str,
        build: Callable[[int, list[str]], object],
        window_days: int = 730,
        description: str = "",
    ) -> None:
        self.name = name
        self.build = build
        self.window_days = window_days
        self.description = description

    def params(self):
        return {
            "window_days": self.window_days,
            "target": "log1p",
            "futr_exog": FUTURE_EXOG,
            "spec": self.description,
        }

    def fit_predict(self, train, future, horizon, oil=None):
        from neuralforecast import NeuralForecast  # noqa: PLC0415  (Colab only)

        cutoff = train["ds"].max()
        tr = train[train["ds"] > cutoff - pd.Timedelta(days=self.window_days)]
        df = tr[["unique_id", "ds"]].assign(y=np.log1p(tr["y"].to_numpy()).astype("float32"))
        df = df.merge(_exog(tr, cutoff), on=["unique_id", "ds"])
        futr = _exog(future, cutoff)

        model = self.build(horizon, FUTURE_EXOG)
        nf = NeuralForecast(models=[model], freq="D")
        nf.fit(df=df)
        out = nf.predict(futr_df=futr)
        if "unique_id" not in out.columns:
            out = out.reset_index()
        col = [c for c in out.columns if c not in ("unique_id", "ds", "index")][0]
        out = out.rename(columns={col: "yhat"})[["unique_id", "ds", "yhat"]]
        out["yhat"] = np.expm1(out["yhat"].astype(float))
        return out


class ChronosBolt(ForecastModel):
    """Zero-shot Chronos-Bolt, median of the predicted quantiles."""

    model_family = "foundation"

    def __init__(
        self,
        size: str = "base",
        context_days: int = 2048,
        batch_size: int = 256,
        device: str | None = None,
    ) -> None:
        self.size = size
        self.name = "chronos_bolt" if size == "base" else f"chronos_bolt_{size}"
        self.context_days = context_days
        self.batch_size = batch_size
        self.device = device

    def params(self):
        return {
            "checkpoint": f"amazon/chronos-bolt-{self.size}",
            "context_days": self.context_days,
            "target": "log1p",
            "point_forecast": "median (quantile 0.5)",
            "covariates": "none (zero-shot)",
        }

    def fit_predict(self, train, future, horizon, oil=None):
        import torch  # noqa: PLC0415  (Colab only)
        from chronos import BaseChronosPipeline  # noqa: PLC0415

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        pipe = BaseChronosPipeline.from_pretrained(
            f"amazon/chronos-bolt-{self.size}",
            device_map=device,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )
        torch.manual_seed(config.SEED)
        cutoff = train["ds"].max()
        tr = train[train["ds"] > cutoff - pd.Timedelta(days=self.context_days)]
        tr = tr.sort_values(["unique_id", "ds"])
        ids, contexts = [], []
        for uid, g in tr.groupby("unique_id", sort=True):
            ids.append(uid)
            contexts.append(torch.tensor(np.log1p(g["y"].to_numpy()), dtype=torch.float32))

        medians = []
        for i in range(0, len(contexts), self.batch_size):
            q, _ = pipe.predict_quantiles(
                contexts[i : i + self.batch_size],
                prediction_length=horizon,
                quantile_levels=[0.5],
            )
            medians.append(q[..., 0].float().cpu().numpy())
        med = np.concatenate(medians, axis=0)

        dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon, freq="D")
        out = pd.DataFrame(
            {
                "unique_id": np.repeat(ids, horizon),
                "ds": np.tile(dates, len(ids)),
                "yhat": np.expm1(med.reshape(-1)),
            }
        )
        return out


def _steps(default: int) -> int:
    """Training steps; ``PF_NN_MAX_STEPS`` overrides it for quick smoke runs."""
    return int(os.environ.get("PF_NN_MAX_STEPS", default))


def _nhits(h: int, exog: list[str]):
    from neuralforecast.losses.pytorch import MSE  # noqa: PLC0415
    from neuralforecast.models import NHITS  # noqa: PLC0415

    return NHITS(
        h=h,
        input_size=56,
        futr_exog_list=exog,
        scaler_type="robust",
        loss=MSE(),  # squared error on log1p = the RMSLE objective
        max_steps=_steps(1500),
        batch_size=64,
        windows_batch_size=512,
        learning_rate=1e-3,
        random_seed=config.SEED,
        alias="nhits",
        enable_progress_bar=False,
    )


def _tft(h: int, exog: list[str]):
    from neuralforecast.losses.pytorch import MSE  # noqa: PLC0415
    from neuralforecast.models import TFT  # noqa: PLC0415

    return TFT(
        h=h,
        input_size=56,
        hidden_size=64,
        futr_exog_list=exog,
        scaler_type="robust",
        loss=MSE(),  # squared error on log1p = the RMSLE objective
        max_steps=_steps(1000),
        batch_size=64,
        windows_batch_size=256,
        learning_rate=1e-3,
        random_seed=config.SEED,
        alias="tft",
        enable_progress_bar=False,
    )


def _tide(h: int, exog: list[str]):
    from neuralforecast.losses.pytorch import MSE  # noqa: PLC0415
    from neuralforecast.models import TiDE  # noqa: PLC0415

    return TiDE(
        h=h,
        input_size=56,
        futr_exog_list=exog,
        scaler_type="robust",
        loss=MSE(),  # squared error on log1p = the RMSLE objective
        max_steps=_steps(1500),
        batch_size=64,
        windows_batch_size=512,
        learning_rate=1e-3,
        random_seed=config.SEED,
        alias="tide",
        enable_progress_bar=False,
    )


def colab_models() -> dict[str, Callable[[], ForecastModel]]:
    """Factories for the heavy line-up (run in Colab)."""
    return {
        "nhits": lambda: NeuralModel(
            "nhits", _nhits, description="NHITS(input 56, 1500 steps, robust scaler)"
        ),
        "tft": lambda: NeuralModel(
            "tft", _tft, description="TFT(input 56, hidden 64, 1000 steps, robust scaler)"
        ),
        "tide": lambda: NeuralModel(
            "tide", _tide, description="TiDE(input 56, 1500 steps), fallback if TFT is too slow"
        ),
        "chronos_bolt": lambda: ChronosBolt("base"),
        "chronos_bolt_small": lambda: ChronosBolt("small"),
    }
