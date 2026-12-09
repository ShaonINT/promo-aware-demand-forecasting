import streamlit as st

import appdata

data = appdata.load()
meta = data.meta
q = meta["intervals"]["quantiles"]
members = ", ".join(f"{appdata.label(m)} ({p})" for m, p in meta["member_platforms"].items())

st.title("Methods and limits")
st.markdown(
    f"""
### Data
The Kaggle *Store Sales - Time Series Forecasting* data from Corporación Favorita: daily unit
sales by store and product family, with the number of items on promotion, store metadata,
holidays and the oil price. Training runs to **{meta["cutoff"]}**; the forecast covers the 16
days in the competition's test file, whose promotions are known in advance.

### Evaluation
- Walk-forward: eight cutoffs 28 days apart, each forecasting 16 days ahead.
- Folds 1-6 choose the model; folds 7-8 are a holdout, opened once, after the choice was saved
  with the code version that made it.
- RMSLE is the headline metric (the competition's metric). WAPE, bias and promotion-day errors
  are reported alongside it.
- Oil prices and store transactions enter only up to each cutoff; automated tests fail if any
  later value leaks in.

### Final model
The **{appdata.label(meta["chosen_model"])}** averages {members}, each refitted on all
data to the cutoff. No model runs in this app: it reads forecasts computed offline.

### Ranges
Split conformal prediction on the log scale, calibrated on the chosen model's errors on folds
1-6, separately for promotion days and normal days. Half-widths on the log scale:
80% range {q["normal"]["0.80"]:.3f} (normal) and {q["promo"]["0.80"]:.3f} (promotion);
95% range {q["normal"]["0.95"]:.3f} and {q["promo"]["0.95"]:.3f}.

### Limits
- Conformal coverage assumes past errors resemble future ones. Holdout coverage is the evidence;
  a shock outside the history (a new store, an earthquake like April 2016) would break it.
- Ranges are per store, family and day. They do not add up to a range for totals.
- The promotion lift is model-implied from non-randomised history, not a causal estimate.
- Sales are units (some families are sold by weight). There are no prices or margins in the
  data, so stock decisions here are about units, not cost.
- The data ends in August 2017. This is a method demonstration, not a live forecast.

### Reproducibility
Code version `{meta["git_commit"]}`, exported {meta["created_at"][:10]}. Every number in this
app is read from files the pipeline wrote; nothing is typed in by hand.

### Data and attribution
{meta["attribution"]}
"""
)
