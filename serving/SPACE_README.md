---
title: Promo-aware Demand Forecasting API
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: API for promotion-aware retail demand forecasts
---

# Promo-aware demand forecasting: API

Backend for the promotion-aware demand forecasting web app. It serves pre-computed
forecasts and evaluation results for the public Kaggle Favorita store-sales data, forecasts
users' own uploaded sales files (processed in memory, never stored), and runs a grounded
assistant that answers only through the app's own data tools.

- Source code, method and model card: https://github.com/ShaonINT/promo-aware-demand-forecasting
- Health check: `/api/health`

Data: Corporación Favorita, via the Kaggle competition "Store Sales - Time Series
Forecasting". Only derived results and the last 8 weeks of daily history per series are
included; the raw competition files are not.
