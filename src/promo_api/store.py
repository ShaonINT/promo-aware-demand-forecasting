"""Read-only access to the exported Favorita results in serving/data.

Everything the case-study pages show comes from files written by
``promo-forecast export``. They are loaded once, checked against the data
contract, and turned into the JSON shapes the frontend needs. Nothing here
trains or runs a model.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

FORECAST_COLS = {
    "unique_id", "store_nbr", "family", "ds", "onpromotion", "is_holiday",
    "yhat", "lo80", "hi80", "lo95", "hi95", "scenario_with_promo", "scenario_no_promo",
}  # fmt: skip
HISTORY_COLS = {"unique_id", "store_nbr", "family", "ds", "y", "onpromotion", "is_closed"}
TABLES = (
    "leaderboard_selection",
    "holdout",
    "subsets_selection",
    "conformal_holdout",
    "stocking_holdout",
    "promo_within_series_selection",
    "diebold_mariano_selection",
    "tuning_addendum",
)
LEVELS = ("0.80", "0.95")

MODEL_LABELS = {
    "ensemble": "Ensemble (XGBoost + LightGBM + TFT)",
    "ensemble_tuned": "Ensemble, tuned LightGBM",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "lightgbm_tuned": "LightGBM, tuned",
    "tft": "Temporal Fusion Transformer",
    "nhits": "N-HiTS",
    "chronos_bolt": "Chronos-Bolt (zero-shot)",
    "auto_ets": "AutoETS",
    "auto_arima": "AutoARIMA",
    "auto_theta": "AutoTheta",
    "mstl": "MSTL",
    "ridge": "Ridge regression",
    "adida": "ADIDA",
    "seasonal_naive": "Seasonal naive (last week)",
    "naive": "Naive (last value)",
    "moving_average_28": "28-day moving average",
}
SEGMENTS = {
    "all": "All series-days",
    "open_stores_only": "Stores already trading at the cutoff",
    "normal_days": "Normal days",
    "promo_days": "Promotion days",
    "smooth_or_erratic": "Smooth or erratic demand",
    "intermittent_or_lumpy": "Intermittent or lumpy demand",
    "all_zero_last_year": "No sales in the past year",
}


class DataContractError(RuntimeError):
    """The files in serving/data do not match what the API expects."""


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def _records(df: pd.DataFrame) -> list[dict]:
    """JSON-safe records: dates as ISO strings, NaN as None."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    out = out.astype(object).where(out.notna(), None)
    return out.to_dict("records")


def upper_bound(yhat, onpromotion, quantiles: dict, level: str) -> np.ndarray:
    """Top of the conformal range: expm1(log1p(yhat) + q).

    ``quantiles`` is the promotion-aware dict (``normal``/``promo``) or the
    pooled one (``all``).
    """
    yhat = np.asarray(yhat, float)
    if "all" in quantiles:
        q = np.full(len(yhat), quantiles["all"][level])
    else:
        promo = np.asarray(onpromotion) > 0
        q = np.where(promo, quantiles["promo"][level], quantiles["normal"][level])
    return np.expm1(np.log1p(yhat) + q)


@dataclass(frozen=True)
class Store:
    forecast: pd.DataFrame
    history: pd.DataFrame
    stores: pd.DataFrame
    tables: dict[str, pd.DataFrame]
    meta: dict

    # ---- loading -----------------------------------------------------------
    @classmethod
    def load(cls, data_dir: Path) -> Store:
        d = Path(data_dir)
        store = cls(
            forecast=pd.read_parquet(d / "forecast.parquet"),
            history=pd.read_parquet(d / "history.parquet"),
            stores=pd.read_parquet(d / "stores.parquet"),
            tables={t: pd.read_csv(d / f"{t}.csv") for t in TABLES},
            meta=json.loads((d / "meta.json").read_text()),
        )
        store.check()
        return store

    def check(self) -> None:
        """Raise DataContractError if the files are incomplete or inconsistent."""
        fc, hist, meta = self.forecast, self.history, self.meta
        if missing := FORECAST_COLS - set(fc.columns):
            raise DataContractError(f"forecast.parquet lacks {sorted(missing)}")
        if missing := HISTORY_COLS - set(hist.columns):
            raise DataContractError(f"history.parquet lacks {sorted(missing)}")
        n_days = fc["ds"].nunique()
        if n_days != 16 or len(fc) != meta["n_series"] * n_days:
            raise DataContractError("forecast must hold 16 days for every series")
        if fc[["yhat", "lo80", "hi80", "lo95", "hi95"]].isna().any().any():
            raise DataContractError("forecast has missing values")
        eps = 1e-9
        nested = (
            (fc["lo95"] <= fc["lo80"] + eps)
            & (fc["lo80"] <= fc["yhat"] + eps)
            & (fc["yhat"] <= fc["hi80"] + eps)
            & (fc["hi80"] <= fc["hi95"] + eps)
        )
        if not nested.all():
            raise DataContractError("ranges are not nested around the forecast")
        if hist["ds"].max() >= fc["ds"].min():
            raise DataContractError("history overlaps the forecast window")
        if set(hist["unique_id"]) != set(fc["unique_id"]):
            raise DataContractError("history and forecast cover different series")
        if str(fc["ds"].min().date()) != meta["forecast_start"]:
            raise DataContractError("meta.json forecast_start does not match the forecast")

    # ---- shared pieces -----------------------------------------------------
    def _table(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    def coverage(self, method: str = "promo_aware") -> dict:
        """Holdout coverage per level and day type."""
        c = self._table("conformal_holdout")
        c = c[c["method"] == method]
        return {
            f"{lv:.2f}": {r["day"]: float(r["coverage"]) for _, r in g.iterrows()}
            for lv, g in c.groupby("level")
        }

    def stocking(self, level: str = "0.80") -> dict:
        s = self._table("stocking_holdout")
        s = s[np.isclose(s["level"], float(level))]
        out: dict = {}
        for _, r in s.iterrows():
            out.setdefault(r["method"], {})[r["day"]] = {
                "service_level": float(r["service_level"]),
                "fill_rate": float(r["fill_rate"]),
                "buffer_units_per_day": float(r["buffer_units_per_day"]),
            }
        return out

    def lift_by_family(self) -> pd.DataFrame:
        fc = self.forecast.assign(
            extra=self.forecast["scenario_with_promo"] - self.forecast["scenario_no_promo"],
            promo_day=self.forecast["onpromotion"] > 0,
        )
        g = (
            fc.groupby("family")
            .agg(
                with_promo=("scenario_with_promo", "sum"),
                no_promo=("scenario_no_promo", "sum"),
                extra_units=("extra", "sum"),
                promo_share=("promo_day", "mean"),
            )
            .reset_index()
        )
        g["lift"] = g["with_promo"] / g["no_promo"] - 1
        return g.sort_values("lift", ascending=False, ignore_index=True)

    def total_lift(self) -> dict:
        w = float(self.forecast["scenario_with_promo"].sum())
        n = float(self.forecast["scenario_no_promo"].sum())
        return {"lift": w / n - 1, "extra_units": w - n, "share_of_forecast": (w - n) / w}

    # ---- endpoints ---------------------------------------------------------
    def catalog(self) -> dict:
        st = self.stores.sort_values("store_nbr")
        return {
            "stores": [
                {"id": int(r.store_nbr), "city": r.city, "state": r.state, "type": r.type}
                for r in st.itertuples()
            ],
            "families": sorted(self.forecast["family"].unique().tolist()),
        }

    def overview(self) -> dict:
        meta, fc, hist = self.meta, self.forecast, self.history
        ho = self._table("holdout").set_index("model")
        chosen = meta["chosen_model"]
        within = self._table("promo_within_series_selection").set_index("model").loc[chosen]
        dm = self._table("diebold_mariano_selection").set_index("other")
        stock = self.stocking("0.80")
        pooled_cov = self.coverage("pooled")["0.80"]
        h_tot = hist.groupby("ds", as_index=False)["y"].sum()
        f_tot = fc.groupby("ds", as_index=False)["yhat"].sum()
        runner = meta["runner_up"]
        return {
            "meta": self.public_meta(),
            "kpis": {
                "forecast_units": float(fc["yhat"].sum()),
                "n_series": int(meta["n_series"]),
                "n_stores": int(fc["store_nbr"].nunique()),
                "n_families": int(fc["family"].nunique()),
                "holdout_wape": float(ho.loc[chosen, "mean_wape"]),
                "holdout_rmsle": float(ho.loc[chosen, "mean_rmsle"]),
                "baseline_rmsle": float(ho.loc["seasonal_naive", "mean_rmsle"]),
                "baseline_wape": float(ho.loc["seasonal_naive", "mean_wape"]),
                **{f"promo_{k}": v for k, v in self.total_lift().items()},
                "buffer_pooled": stock["pooled"]["all"]["buffer_units_per_day"],
                "buffer_aware": stock["promo_aware"]["all"]["buffer_units_per_day"],
                "service_pooled": stock["pooled"]["all"]["service_level"],
                "service_aware": stock["promo_aware"]["all"]["service_level"],
            },
            "daily": {
                "history": _records(h_tot.rename(columns={"y": "units"})),
                "forecast": _records(f_tot.rename(columns={"yhat": "units"})),
            },
            "lift": _records(
                self.lift_by_family()
                .query("promo_share >= 0.05")
                .head(7)[["family", "lift", "extra_units", "promo_share"]]
            ),
            "evidence": {
                "n_models": int(len(self._table("leaderboard_selection"))),
                "runner_up": runner,
                "runner_up_holdout_rmsle": float(ho.loc[runner, "mean_rmsle"]),
                "dm_p_vs_runner_up": float(dm.loc[runner, "p_value"]),
                "promo_rmsle_within": float(within["promo_rmsle_within"]),
                "normal_rmsle_within": float(within["normal_rmsle_within"]),
                "pooled_cov_normal": pooled_cov["normal"],
                "pooled_cov_promo": pooled_cov["promo"],
            },
        }

    def series(self, store: int, family: str) -> dict:
        uid = f"{store}__{family}"
        f = self.forecast[self.forecast["unique_id"] == uid].sort_values("ds")
        if f.empty:
            raise KeyError(uid)
        h = self.history[(self.history["unique_id"] == uid) & (self.history["is_closed"] == 0)]
        h = h.sort_values("ds")
        last16 = h[h["ds"] > h["ds"].max() - pd.Timedelta(days=16)]["y"].sum()
        cols = ["ds", "onpromotion", "is_holiday", "yhat", "lo80", "hi80", "lo95", "hi95"]
        return {
            "store": store,
            "family": family,
            "summary": {
                "forecast_units": float(f["yhat"].sum()),
                "previous_16_units": float(last16),
                "promo_days_ahead": int((f["onpromotion"] > 0).sum()),
            },
            "coverage": self.coverage("promo_aware"),
            "history": _records(h[["ds", "y", "onpromotion"]]),
            "forecast": _records(f[cols]),
        }

    def promotions(self) -> dict:
        w = self._table("promo_within_series_selection")
        keep = [self.meta["chosen_model"], *self.meta["members"], "seasonal_naive"]
        w = w[w["model"].isin(keep)].assign(label=lambda d: d["model"].map(label))
        return {
            "total": self.total_lift(),
            "promo_share_series_days": float((self.forecast["onpromotion"] > 0).mean()),
            "models": [label(m) for m in self.meta["promo_scenario"]["models"]],
            "by_family": _records(self.lift_by_family()),
            "within_series": _records(w),
        }

    def inventory(
        self,
        level: str = "0.80",
        family: str = "GROCERY I",
        unit_cost: float = 2.0,
        holding_rate: float = 0.25,
    ) -> dict:
        """Holdout stocking results, money at the given assumptions, and a stock plan."""
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        stock = self.stocking(level)
        freed = (
            stock["pooled"]["all"]["buffer_units_per_day"]
            - stock["promo_aware"]["all"]["buffer_units_per_day"]
        )
        f = self.forecast[self.forecast["family"] == family]
        if f.empty:
            raise KeyError(family)
        q = self.meta["intervals"]
        f = f.assign(
            stock_aware=upper_bound(f["yhat"], f["onpromotion"], q["quantiles"], level),
            stock_pooled=upper_bound(f["yhat"], f["onpromotion"], q["pooled_quantiles"], level),
            promo=f["onpromotion"] > 0,
        )
        plan = (
            f.groupby("ds")
            .agg(
                forecast=("yhat", "sum"),
                stock_aware=("stock_aware", "sum"),
                stock_pooled=("stock_pooled", "sum"),
                stores_on_promo=("promo", "sum"),
            )
            .reset_index()
        )
        return {
            "level": level,
            "holdout": stock,
            "money": {
                "assumptions": {"unit_cost": unit_cost, "holding_rate_per_year": holding_rate},
                "buffer_units_freed": freed,
                "capital_released": freed * unit_cost,
                "holding_cost_saved_per_year": freed * unit_cost * holding_rate,
                "note": (
                    "The data has no prices or costs. Unit cost and holding rate are "
                    "assumptions to set for your business; the unit figures are measured."
                ),
            },
            "family": family,
            "plan": _records(plan),
        }

    def evidence(self) -> dict:
        t = self.tables
        lb = t["leaderboard_selection"].assign(label=lambda d: d["model"].map(label))
        dm = t["diebold_mariano_selection"].assign(
            label=lambda d: d["other"].map(label),
            significant=lambda d: d["chosen_better"] & (d["p_holm"] < 0.05),
        )
        ho = t["holdout"].assign(label=lambda d: d["model"].map(label))
        seg = t["subsets_selection"]
        keep = [self.meta["chosen_model"], *self.meta["members"], "seasonal_naive"]
        seg = seg[seg["model"].isin(keep)].assign(
            label=lambda d: d["model"].map(label), segment=lambda d: d["subset"].map(SEGMENTS)
        )
        tu = t["tuning_addendum"].assign(label=lambda d: d["model"].map(label))
        return {
            "selection_rule": self.meta["selection_rule"],
            "chosen": self.meta["chosen_model"],
            "leaderboard": _records(lb),
            "diebold_mariano": _records(dm),
            "holdout": _records(ho),
            "coverage": _records(t["conformal_holdout"]),
            "segments": _records(seg),
            "tuning": _records(tu),
        }

    def public_meta(self) -> dict:
        m = self.meta
        keys = (
            "chosen_model", "members", "member_platforms", "selection_rule", "runner_up",
            "cutoff", "forecast_start", "forecast_end", "n_series", "git_commit",
            "created_at", "attribution", "promo_scenario",
        )  # fmt: skip
        out = {k: m[k] for k in keys if k in m}
        out["chosen_label"] = label(m["chosen_model"])
        out["intervals"] = m["intervals"]
        return out


def data_dir() -> Path:
    env = os.environ.get("PF_SERVING_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "serving" / "data"


@lru_cache(maxsize=1)
def get_store() -> Store:
    return Store.load(data_dir())
