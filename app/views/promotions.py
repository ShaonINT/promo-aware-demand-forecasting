import streamlit as st

import appdata
import charts

data = appdata.load()
fc, meta, t = data.forecast, data.meta, data.tables
models = " and ".join(appdata.label(m) for m in meta["promo_scenario"]["models"])

st.title("Promotions")
st.markdown(
    f"""
How much of the coming demand do the models tie to the planned promotions? {models} were
refitted on all history and asked for the same 16 days twice: once with the promotions in the
plan, once with none. The gap is the **model-implied promotion lift**.

This is a what-if read of the models, not a causal estimate. Promotions in this data were not
randomised, so the models learn how sales moved when items were on promotion, including
anything that tends to coincide with promotions. A family whose promotions cluster in a
season will show that season in its lift.
"""
)

g = fc.assign(
    extra=fc["scenario_with_promo"] - fc["scenario_no_promo"], promo_day=fc["onpromotion"] > 0
)
by_fam = (
    g.groupby("family")
    .agg(
        with_promo=("scenario_with_promo", "sum"),
        no_promo=("scenario_no_promo", "sum"),
        extra_units=("extra", "sum"),
        promo_share=("promo_day", "mean"),
    )
    .reset_index()
)
by_fam["lift"] = by_fam["with_promo"] / by_fam["no_promo"] - 1
total_lift = g["scenario_with_promo"].sum() / g["scenario_no_promo"].sum() - 1

c1, c2, c3 = st.columns(3)
c1.metric("Lift across all lines, 16 days", f"{total_lift:+.1%}")
c2.metric("Extra units tied to promotions", appdata.fmt_units(g["extra"].sum()))
c3.metric("Series-days with a promotion planned", f"{g['promo_day'].mean():.0%}")

min_share = st.slider(
    "Only families with at least this share of series-days on promotion",
    0.0, 0.5, 0.05, 0.05, format="%.2f",
)  # fmt: skip
shown = by_fam[by_fam["promo_share"] >= min_share]
st.altair_chart(charts.lift_chart(shown), width="stretch")
st.caption(
    f"{len(shown)} of {len(by_fam)} families shown. Families with few promotion days have "
    "little to lift, so their bars say little."
)

st.subheader("Promotion days are easier to forecast")
w = t["promo_within_series_selection"].copy()
w = w[w["model"].isin([meta["chosen_model"], *meta["members"], "seasonal_naive"])]
w["model"] = w["model"].map(appdata.label)
st.markdown(
    "Comparing each store-product line with itself on the selection folds removes the mix "
    "effect (promoted lines tend to be high-volume lines, which are easier in relative terms)."
)
st.dataframe(
    w.rename(
        columns={
            "model": "Model",
            "n_series_folds": "Line-folds with both day types",
            "normal_rmsle_within": "RMSLE, normal days",
            "promo_rmsle_within": "RMSLE, promotion days",
            "share_promo_worse": "Share of lines worse on promotion days",
        }
    )
    .style.format(precision=3)
    .format({"Share of lines worse on promotion days": "{:.0%}"}),
    hide_index=True,
    width="stretch",
)
