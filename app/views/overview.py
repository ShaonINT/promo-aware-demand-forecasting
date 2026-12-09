import pandas as pd
import streamlit as st

import appdata
import charts

data = appdata.load()
fc, hist, meta, t = data.forecast, data.history, data.meta, data.tables

ho = t["holdout"].set_index("model")
chosen = meta["chosen_model"]
naive = ho.loc["seasonal_naive"]
best = ho.loc[chosen]
cov = t["conformal_holdout"]
pa80 = cov[(cov["method"] == "promo_aware") & (cov["level"] == 0.8) & (cov["day"] == "all")].iloc[0]
stock = t["stocking_holdout"]


def _buffer(method: str) -> float:
    row = stock[(stock["method"] == method) & (stock["level"] == 0.8) & (stock["day"] == "all")]
    return float(row["buffer_units_per_day"].iloc[0])


buffer_cut = 1 - _buffer("promo_aware") / _buffer("pooled")
extra = (fc["scenario_with_promo"] - fc["scenario_no_promo"]).sum()
promo_share = extra / fc["scenario_with_promo"].sum()

n_stores, n_families = fc["store_nbr"].nunique(), fc["family"].nunique()
start, end = pd.Timestamp(meta["forecast_start"]), pd.Timestamp(meta["forecast_end"])
scenario_models = " and ".join(appdata.label(m) for m in meta["promo_scenario"]["models"])
pooled80 = cov[(cov["method"] == "pooled") & (cov["level"] == 0.8)].set_index("day")["coverage"]
n_models = len(t["leaderboard_selection"])
dm = t["diebold_mariano_selection"].set_index("other")
within = t["promo_within_series_selection"].set_index("model").loc[chosen]

st.title("Promotion-aware demand forecast")
st.markdown(
    f"Daily unit sales for **{meta['n_series']:,} store-product lines** "
    f"({n_stores} stores × {n_families} product families) of an Ecuadorian grocery chain, "
    f"forecast for **{start:%d %b} to {end:%d %b %Y}** "
    f"using the promotions already planned for those days."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast, next 16 days", appdata.fmt_units(fc["yhat"].sum()) + " units")
c2.metric(
    "Holdout error",
    f"{best['mean_wape']:.1%} WAPE",
    f"{best['mean_rmsle'] / naive['mean_rmsle'] - 1:+.0%} RMSLE vs baseline",
    delta_color="inverse",
    help="Folds 7-8 (July-August 2017), never used to choose the model. WAPE = total absolute "
    "error / total sales. The change is RMSLE against repeating last week's sales "
    "(seasonal naive).",
)
c3.metric(
    "Promotion-driven share",
    f"{promo_share:.1%}",
    help="Share of forecast units the models tie to promotions: the forecast with the planned "
    f"promotions minus one with none, from {scenario_models} refitted on all data. "
    "A model-implied what-if, not a causal estimate.",
)
c4.metric(
    "Buffer stock saved",
    f"{buffer_cut:.0%}",
    help="Stocking every line to the top of its 80% range on the holdout: promotion-aware "
    "ranges hold this much less stock above the forecast than one pooled range, with a "
    "higher no-shortfall rate.",
)

st.subheader("All stores, daily units")
h_tot = hist.groupby("ds", as_index=False)["y"].sum().rename(columns={"y": "units"})
f_tot = fc.groupby("ds", as_index=False)["yhat"].sum().rename(columns={"yhat": "units"})
st.altair_chart(charts.total_chart(h_tot, f_tot), width="stretch")
st.caption(
    "Ranges are shown per store-product line (see Forecast explorer). They are not summed "
    "here: adding per-line ranges does not give a valid range for the total."
)

st.subheader("What the evidence says")
st.markdown(
    f"""
- **Model choice was fixed before the holdout was opened.** {n_models} models were compared on six
  monthly walk-forward folds. The {appdata.label(chosen)} won on the pre-registered rule
  (lowest mean RMSLE; within 1%, better promotion-day error decides). On the two holdout folds
  XGBoost alone scored slightly better ({ho.loc["xgboost", "mean_rmsle"]:.4f} vs
  {best["mean_rmsle"]:.4f} RMSLE). The two were statistically indistinguishable on the
  selection folds (Diebold-Mariano p = {dm.loc["xgboost", "p_value"]:.2f}), and the choice was
  not revisited after seeing the holdout.
- **Promotions make demand more predictable, not less.** Within the same store-product line,
  RMSLE on promotion days is {within["promo_rmsle_within"]:.2f} against
  {within["normal_rmsle_within"]:.2f} on normal days, so the gain is not only a mix effect.
- **One range for every day is miscalibrated.** A pooled 80% range covered
  {pooled80["normal"]:.0%}
  of normal days and
  {pooled80["promo"]:.0%}
  of promotion days. Calibrating the two day types separately brings both close to 80%
  (overall {pa80["coverage"]:.1%}) and narrows promotion-day ranges.
"""
)
