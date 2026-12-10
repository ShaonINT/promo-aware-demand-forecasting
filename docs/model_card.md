# Model card: promotion-aware demand forecast

Every number below is produced by code in this repository and also shown live in the app's Methods page
(`/api/evidence`, `/api/overview`). Values are from export `serving/data/meta.json`.

## Model
- **Chosen model:** equal-weight ensemble of XGBoost, LightGBM and a Temporal Fusion Transformer, each refitted on all data up to 2017-08-15.
- **Task:** daily unit sales, 16 days ahead (2017-08-16 to 2017-08-31), for 1,782 store × product-family series (54 stores, 33 families).
- **Inputs:** sales lags and rolling statistics on log1p(sales); calendar, holidays and events; store metadata; items on promotion (known in advance); oil price and store transactions only up to each cutoff (enforced by tests).
- **Objective:** squared error on log1p(sales), i.e. the RMSLE competition metric.

## How it was chosen
- Eight walk-forward folds, 28 days apart, 16-day horizon each.
- Folds 1 to 6 select; folds 7 and 8 are a holdout opened once, after the choice and the code version were saved.
- Rule fixed before seeing results: lowest mean RMSLE; models within 1% of the leader are ordered by promotion-day WAPE.
- 15 models compared (naive, seasonal naive and 28-day moving average baselines, AutoETS/ARIMA/Theta, MSTL, ADIDA, ridge, XGBoost, LightGBM, N-HiTS, TFT, Chronos-Bolt zero-shot, ensemble).

## Results (holdout, folds 7-8)
| Model | RMSLE | WAPE |
|---|---|---|
| XGBoost | 0.3839 | 12.9% |
| **Ensemble (chosen)** | **0.3871** | **12.8%** |
| LightGBM | 0.3883 | 13.3% |
| Seasonal naive (last week) | 0.5683 | 19.7% |

On the six selection folds the ensemble and XGBoost are statistically tied (Diebold-Mariano p = 0.58); the ensemble was kept because the rule chose it before the holdout. A tuned-LightGBM variant is reported separately as an addendum and did not replace the headline model.

## Uncertainty and stocking
- Split conformal ranges on |log1p error|, calibrated on folds 1-6 separately for promotion and normal days (Mondrian).
- Holdout coverage of the 80% range: 82.5% normal days, 81.0% promotion days. A single pooled range gave 75.3% and 90.0%.
- Stocking to the top of the 80% range: promotion-aware ranges hold 332k buffer units versus 486k pooled (32% less) at a slightly higher service level (91.5% vs 90.7%).
- **Money:** the data has no prices. At an assumed $2 unit cost and 25% annual holding rate, the 153k units released are about $307k of working capital and $77k a year in holding cost. The app lets users change both assumptions.

## Promotion lift
Forecast with planned promotions versus the same days with none: +14.8% overall. This is a model-implied what-if from non-randomised history. It is an **association, not a causal effect**; for example, school-supply promotions coincide with back-to-school season.

## Try-your-data model
Uploaded files get a single LightGBM with the same feature recipe (no exogenous Favorita data), backtested on the file's last 16 days against seasonal naive, with conformal ranges calibrated on up to four earlier 16-day windows. Files are used only for that request: nothing is saved or logged, though Starlette may spool a large upload to a temporary file that is deleted when the request ends. Series whose last 28 days are all zero are forecast as zero, and per-series WAPE is reported as undefined when a series sold nothing in the test window.

## Assistant
A language model (`gemini-3.5-flash-lite`, Gemini API free tier, temperature 0.1) answers only through six deterministic tools: five over these results and the user's upload, and one that searches this model card, the README and the data notes. Document search is BM25 over heading-level sections (no embedding model, so no extra memory or API calls); passages that score low or match under half of the question's weighted terms are dropped, so an uncovered question returns nothing and the assistant says so. Method answers cite the section they use. An evaluation set of 20 questions (`src/promo_api/evaluate.py`, `make eval-assistant`) scores tool routing, required facts, and grounding: every number in an answer must match a tool result, the question or the system prompt, allowing for rounding (within 5% or 0.6) and unit changes (fraction to percent, thousands, millions). Questions and a summary of any upload go to Google's free-tier Gemini API, which Google may use to improve its products. It includes four method questions answered from the documents (with a required citation) two method questions the documents do not cover, which must be declined, and two questions about an uploaded file. Free-tier quotas are per model, so when the pinned model's daily allowance runs out the turn is retried on `gemini-3.1-flash-lite`, then `gemini-3.5-flash`; when all are used up the app says so instead of failing silently. Last full local run (`results/assistant_eval.json`, 18 questions): 18 of 18. Latest run against the live site (`results/assistant_eval_live.json`, 20 questions, answered by the fallback model): 20 of 20 on routing, facts and grounding. Earlier runs found two real faults, both fixed in the tools rather than the test: ratios returned as fractions were read out as "2.12" instead of "+212%", and a money question was answered at the 95% level instead of the 80% headline.

## Limits and intended use
- Method demonstration on public data ending August 2017; not a live forecast.
- Not for causal promotion ROI, new stores or products, or item-level ordering.
- Coverage assumes future errors resemble past ones; shocks outside the history (e.g. the April 2016 earthquake) break it.
- Ranges are per series and day and do not add up to a range for totals.

## Data
Corporación Favorita, via the Kaggle competition "Store Sales - Time Series Forecasting". The raw competition files are not committed or deployed. Published: forecasts and test results, the last 8 weeks of daily sales and promotion counts per series (shown in the app's charts), and the store list (number, city, state, type).
