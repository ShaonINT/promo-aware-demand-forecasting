import streamlit as st

import appdata
import charts

data = appdata.load()
meta, t = data.meta, data.tables
chosen = meta["chosen_model"]

st.title("Model evidence")
st.markdown(
    f"""
Every model forecast the same 16 days from eight monthly cutoffs in 2017. Folds 1-6 chose the
model; folds 7-8 were locked until the choice was written down. The selection rule:

> {meta["selection_rule"]}
"""
)

st.subheader("Selection folds 1-6")
lb = t["leaderboard_selection"].assign(label=lambda d: d["model"].map(appdata.label))
st.altair_chart(charts.leaderboard_chart(lb, chosen), width="stretch")

st.subheader("Is the winner really better? Diebold-Mariano tests")
dm = t["diebold_mariano_selection"].assign(other=lambda d: d["other"].map(appdata.label))
st.markdown(
    f"Daily loss differences between the {appdata.label(chosen)} and each other model "
    "(Newey-West variance, Holm-adjusted p-values across the comparisons)."
)
st.dataframe(
    dm[["other", "mean_diff", "stat", "p_holm", "chosen_better"]]
    .rename(
        columns={
            "other": "Compared with",
            "mean_diff": "Mean loss difference",
            "stat": "DM statistic",
            "p_holm": "p (Holm)",
            "chosen_better": "Significantly better at 5%",
        }
    )
    .assign(
        **{
            "Significantly better at 5%": lambda d: (
                d["Significantly better at 5%"] & (d["p (Holm)"] < 0.05)
            )
        }
    )
    .style.format(
        {"Mean loss difference": "{:+.4f}", "DM statistic": "{:.2f}", "p (Holm)": "{:.2g}"}
    ),
    hide_index=True,
    width="stretch",
)

st.subheader("Holdout folds 7-8, opened once")
ho = t["holdout"].assign(model=lambda d: d["model"].map(appdata.label))
st.dataframe(
    ho[["model", "mean_rmsle", "mean_wape", "mean_promo_wape", "mean_bias", "platform"]]
    .rename(
        columns={
            "model": "Model",
            "mean_rmsle": "RMSLE",
            "mean_wape": "WAPE",
            "mean_promo_wape": "WAPE, promotion days",
            "mean_bias": "Bias",
            "platform": "Ran on",
        }
    )
    .style.format(
        {"RMSLE": "{:.4f}", "WAPE": "{:.1%}", "WAPE, promotion days": "{:.1%}", "Bias": "{:+.1%}"}
    ),
    hide_index=True,
    width="stretch",
)

st.subheader("Prediction ranges on the holdout")
st.altair_chart(charts.coverage_chart(t["conformal_holdout"]), width="stretch")
st.caption(
    "Grey tick: the target level. Ranges were calibrated on folds 1-6 only; folds 7-8 test them."
)

with st.expander("Error by segment (selection folds)"):
    seg = t["subsets_selection"]
    seg = seg[seg["model"].isin([chosen, *meta["members"], "seasonal_naive"])]
    piv = seg.pivot_table(index="subset", columns="model", values="rmsle")
    piv.columns = [appdata.label(c) for c in piv.columns]
    names = {
        "all": "All series-days",
        "open_stores_only": "Stores already trading at the cutoff",
        "normal_days": "Normal days",
        "promo_days": "Promotion days",
        "smooth_or_erratic": "Smooth or erratic demand",
        "intermittent_or_lumpy": "Intermittent or lumpy demand",
        "all_zero_last_year": "No sales in the past year",
    }
    piv.index = [names.get(i, i) for i in piv.index]
    piv.index.name = "Segment (RMSLE)"
    st.dataframe(piv.style.format("{:.4f}"), width="stretch")

with st.expander("Hyperparameter tuning addendum"):
    st.markdown(
        "Tuning was run after the main study, as a separate check: Optuna searched on folds 1-4 "
        "and a tuned model was kept only if it also beat the defaults on folds 5-6. The holdout "
        "rows here are not blind, because the holdout had already been opened. The gain is "
        "under 1%, so the headline model stays untuned."
    )
    tu = t["tuning_addendum"].assign(model=lambda d: d["model"].map(appdata.label))
    st.dataframe(
        tu.rename(
            columns={
                "folds": "Folds",
                "model": "Model",
                "rmsle": "RMSLE",
                "wape": "WAPE",
                "promo_wape": "WAPE, promotion days",
            }
        ).style.format({"RMSLE": "{:.4f}", "WAPE": "{:.1%}", "WAPE, promotion days": "{:.1%}"}),
        hide_index=True,
        width="stretch",
    )
