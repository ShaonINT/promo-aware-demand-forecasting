# Promotion-aware demand forecasting

Forecasting daily store sales 16 days ahead when promotions are planned, and sizing safety stock
with ranges that know whether a day is on promotion. Built on the public Kaggle Favorita data
(54 stores × 33 product families, 1,782 series).

**Live app:** https://retailforecasting.imshaon.com · **API:** https://retail-forecasting-api-8k6r.onrender.com/api/health · **Model card:** [docs/model_card.md](docs/model_card.md)

![Overview page](docs/screenshots/overview.png)

## Results

| | Holdout result (2 folds opened once, after the model was chosen) |
|---|---|
| Forecast error | **12.8% WAPE** (RMSLE 0.387) vs 19.7% for "repeat last week" |
| 80% range | held **82.5%** of normal days and **81.0%** of promotion days |
| Safety stock | promotion-aware ranges hold **32% less buffer** (332k vs 486k units) at a slightly higher service level (91.5% vs 90.7%) |
| Money | about **$307k** of working capital released and **$77k a year** in holding cost, at an assumed $2 unit cost and 25% holding rate (the data has no prices; both are adjustable in the app) |
| Promotion lift | forecasts with planned promotions are **+14.8%** higher than the same days without; this is an association, not a causal effect |

Every number is produced by code in this repo and served from `serving/data/`.

## How the model was chosen

1. **Eight walk-forward folds**, 16-day horizon each. Folds 1-6 pick the model; folds 7-8 are a holdout,
   opened once after the choice and the code version were saved.
2. **15 models compared**: naive baselines, AutoETS/ARIMA/Theta, MSTL, ADIDA, ridge, XGBoost, LightGBM,
   N-HiTS, TFT, Chronos-Bolt (zero-shot) and an ensemble.
3. **A rule fixed in advance**: lowest mean RMSLE, with ties (within 1%) broken by promotion-day error.
   It picked an equal-weight ensemble of XGBoost, LightGBM and TFT. XGBoost is statistically tied with it
   (Diebold-Mariano p = 0.58 on the selection folds); the rule's choice was kept.
4. **Leakage guards**: oil prices and store transactions are only used up to each cutoff; tests enforce it.
5. **Ranges**: split conformal on log errors, calibrated separately for promotion and normal days.

## The app

| Page | What it does |
|---|---|
| Overview | Headline results, a store-family forecast with ranges, promotion lift, a money calculator |
| Explorer | Any of the 1,782 series, with the last 8 weeks and the 16-day forecast |
| Try your data | Upload a sales CSV: checks, a backtest against "repeat last week", and a 16-day forecast with ranges |
| Assistant | Questions answered by Gemini through the app's data tools and a search over the model card, README and data notes; each answer shows its sources and cites document sections. Voice in and out |
| Methods | Model card, leaderboard, holdout, coverage and statistical tests |

The assistant is checked by an 18-question eval (`make eval-assistant`) that scores tool routing,
required facts, citations, refusals of questions the documents don't cover, and whether every number
traces back to a tool result or retrieved passage. Latest run, against the live site: 20 of 20 (`results/assistant_eval_live.json`).

## Architecture

```
React + Vite + Tailwind (Vercel)  ──►  FastAPI (Docker on Render)
                                           ├─ serving/data/*.parquet   pre-computed forecasts and results
                                           ├─ promo_forecast.userforecast   LightGBM for uploaded files
                                           └─ promo_api.assistant   Gemini with tool calls (key server-side)
```

The research pipeline (`src/promo_forecast`, `make all`) produces `results/`; `make export` turns those into
the small files the API serves. Heavy deep-learning models ran on Colab (`notebooks/`).

## Run it locally

```bash
uv sync --extra api
make api        # FastAPI on http://127.0.0.1:7860
make web        # React app on http://localhost:5173
make test lint
```

The assistant needs a free Gemini API key in a local `.env` file (`GEMINI_API_KEY=...`; see `.env.example`).
Re-running the pipeline needs the Kaggle files in `data/raw/` (`make download`, Kaggle account required).

## Limits

A method demonstration on data that ends in August 2017, not a live forecast. Not for causal promotion ROI,
new stores or products, or item-level ordering. Details in the [model card](docs/model_card.md).

## Data and licence

Data: Corporación Favorita, via the Kaggle competition
[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting),
used for non-commercial, educational purposes. The raw competition files are not in this repo; it holds
derived results, the last 8 weeks of daily sales per series and the store list. Code: MIT licence.
