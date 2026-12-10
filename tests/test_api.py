"""Backend: data contract, endpoints, upload forecasting, assistant tools and eval scoring."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from promo_api import assistant, evaluate  # noqa: E402
from promo_api.main import app  # noqa: E402
from promo_api.store import DataContractError, Store, data_dir, get_store, upper_bound  # noqa: E402
from promo_forecast import userforecast as uf  # noqa: E402
from promo_forecast.samplefile import make_sample  # noqa: E402

client = TestClient(app)


@pytest.fixture(scope="module")
def store() -> Store:
    return get_store()


# ---- data contract ----------------------------------------------------------
def test_contract_holds(store):
    store.check()
    assert store.forecast["ds"].nunique() == 16


@pytest.mark.parametrize(
    "breaker",
    [
        lambda s: s.forecast.drop(columns=["hi80"]),
        lambda s: s.forecast.iloc[:-1],
        lambda s: s.forecast.assign(lo80=s.forecast["yhat"] * 2 + 1),
        lambda s: s.forecast.assign(yhat=np.nan),
    ],
)
def test_contract_rejects_broken_forecast(store, breaker):
    bad = Store(breaker(store), store.history, store.stores, store.tables, store.meta)
    with pytest.raises(DataContractError):
        bad.check()


def test_history_must_end_before_forecast(store):
    h = pd.concat([store.history, store.history.tail(1).assign(ds=store.forecast["ds"].min())])
    with pytest.raises(DataContractError):
        Store(store.forecast, h, store.stores, store.tables, store.meta).check()


def test_upper_bound_matches_exported_ranges(store):
    """The stocking formula in the API is the one the pipeline used for hi80/hi95."""
    fc = store.forecast
    q = store.meta["intervals"]["quantiles"]
    for level, col in (("0.80", "hi80"), ("0.95", "hi95")):
        np.testing.assert_allclose(
            upper_bound(fc["yhat"], fc["onpromotion"], q, level), fc[col], rtol=1e-6
        )


# ---- endpoints --------------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "/api/health",
        "/api/catalog",
        "/api/overview",
        "/api/promotions",
        "/api/inventory",
        "/api/evidence",
        "/api/series?store=44&family=poultry",
    ],
)
def test_endpoints_ok(path):
    assert client.get(path).status_code == 200


def test_overview_numbers_come_from_tables(store):
    o = client.get("/api/overview").json()
    ho = store.tables["holdout"].set_index("model")
    assert o["kpis"]["holdout_wape"] == pytest.approx(
        ho.loc[store.meta["chosen_model"], "mean_wape"]
    )
    assert o["kpis"]["forecast_units"] == pytest.approx(store.forecast["yhat"].sum())
    assert len(o["daily"]["forecast"]) == 16


def test_money_scales_with_assumptions():
    a = client.get("/api/inventory?unit_cost=2&holding_rate=0.25").json()["money"]
    b = client.get("/api/inventory?unit_cost=4&holding_rate=0.25").json()["money"]
    assert a["buffer_units_freed"] > 0
    assert b["capital_released"] == pytest.approx(2 * a["capital_released"])
    assert a["holding_cost_saved_per_year"] == pytest.approx(0.25 * a["capital_released"])


@pytest.mark.parametrize(
    "path,code",
    [("/api/series?store=999&family=POULTRY", 404), ("/api/inventory?level=0.5", 422),
     ("/api/inventory?unit_cost=-1", 422)],
)  # fmt: skip
def test_bad_requests(path, code):
    assert client.get(path).status_code == code


def test_chat_without_key_is_503(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = client.post("/api/chat", json={"question": "Which families gain most?"})
    assert r.status_code == 503


def test_cors_only_allows_configured_origin():
    r = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_no_raw_kaggle_files_in_serving_data():
    names = {p.name for p in data_dir().iterdir()}
    assert not names & {
        "train.csv",
        "test.csv",
        "transactions.csv",
        "oil.csv",
        "holidays_events.csv",
    }


# ---- upload forecasting -----------------------------------------------------
def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def small_sample() -> pd.DataFrame:
    df = make_sample(days=200)
    return df[df["series_id"].isin(df["series_id"].unique()[:3])]


def test_run_sample_end_to_end(small_sample):
    r = uf.run(_csv(small_sample))
    assert r["summary"]["n_series"] == 3
    fc = pd.DataFrame(r["forecast"])
    assert len(fc) == 3 * 16
    assert (fc["lo95"] <= fc["lo80"] + 1e-9).all() and (fc["lo80"] <= fc["yhat"] + 1e-9).all()
    assert (fc["yhat"] <= fc["hi80"] + 1e-9).all() and (fc["hi80"] <= fc["hi95"] + 1e-9).all()
    assert np.isfinite(fc[["hi80", "hi95"]].to_numpy()).all()
    # Test window comes after every calibration window and is the last 16 days
    b = r["backtest"]
    assert b["calibration_window"][1] < b["window"][0]
    assert b["window"][1] == r["summary"]["history_end"]
    assert 0 <= b["model"]["wape"] < 1 and 0 <= b["baseline"]["wape"] < 1


def test_future_promotions_change_the_forecast(small_sample):
    """Promotions supplied for future rows are used as known-in-advance inputs."""
    base = uf.run(_csv(small_sample))
    no_promo = small_sample.copy()
    no_promo.loc[no_promo["sales"].isna(), "on_promotion"] = 0
    alt = uf.run(_csv(no_promo))
    a = pd.DataFrame(base["forecast"]).set_index(["unique_id", "ds"])["yhat"]
    b = pd.DataFrame(alt["forecast"]).set_index(["unique_id", "ds"])["yhat"]
    promo_rows = pd.DataFrame(base["forecast"]).set_index(["unique_id", "ds"])["on_promotion"] > 0
    assert promo_rows.any()
    assert (a[promo_rows] - b[promo_rows]).abs().max() > 0
    # Days before a series' first promotion day cannot be affected (forecasts are recursive)
    first = promo_rows.groupby(level=0).cumsum().eq(0)
    assert first.any()
    assert np.allclose(a[first], b[first])


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        (lambda d: d.drop(columns=["sales"]), "Missing column"),
        (lambda d: d.assign(date="not a date"), "not YYYY-MM-DD"),
        (lambda d: d.assign(sales=-1), "negative"),
        (lambda d: pd.concat([d, d.head(1)]), "duplicate"),
        (lambda d: d[d["date"] > "2025-05-01"], "under 120 days"),
    ],
)
def test_validation_errors(small_sample, mutate, fragment):
    with pytest.raises(uf.UploadError) as err:
        uf.validate(_csv(mutate(small_sample.copy())))
    assert any(fragment in i for i in err.value.issues)


def test_gaps_are_filled_and_reported(small_sample):
    gappy = small_sample.drop(small_sample.index[10:15])
    c = uf.validate(_csv(gappy))
    assert any(ch["title"].startswith("Missing days") for ch in c.checks)
    assert c.history.groupby("unique_id")["ds"].diff().dropna().dt.days.eq(1).all()


def test_file_without_promotions_is_accepted(small_sample):
    c = uf.validate(_csv(small_sample.drop(columns=["on_promotion"])))
    assert not c.has_promo and (c.future["on_promotion"] == 0).all()


def test_too_many_series_rejected():
    d = pd.DataFrame({"date": "2025-01-01", "series_id": range(uf.MAX_SERIES + 1), "sales": 1})
    with pytest.raises(uf.UploadError, match="limit"):
        uf.validate(_csv(d))


def test_upload_endpoint_returns_issues():
    files = {"file": ("x.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")}
    r = client.post("/api/forecast", files=files)
    assert r.status_code == 422 and r.json()["detail"]["issues"]


def test_sample_and_template_download():
    s = pd.read_csv(io.StringIO(client.get("/api/sample.csv").text))
    assert set(s.columns) == {"date", "series_id", "sales", "on_promotion"}
    assert s["sales"].isna().sum() == s["series_id"].nunique() * 16  # future promotion plan rows
    assert client.get("/api/template.csv").status_code == 200


# ---- assistant tools and eval scoring ---------------------------------------
def test_tools_return_exported_numbers(store):
    t = assistant.Tools(store)
    f = t.call("get_forecast", {"store": 44, "family": "poultry", "date": "2017-08-19"})
    row = store.forecast.query(
        "store_nbr == 44 and family == 'POULTRY' and ds == '2017-08-19'"
    ).iloc[0]
    assert f["days"][0]["forecast"] == pytest.approx(row["yhat"], abs=0.1)
    assert f["days"][0]["range80"][1] == pytest.approx(row["hi80"], abs=0.1)
    lift = t.call("get_promotion_lift", {})
    assert lift["total"]["lift_pct"] == pytest.approx(store.total_lift()["lift"] * 100, abs=0.05)
    assert "not a causal" in lift["caveat"]
    assert t.call("get_model_results", {"stage": "selection"})["leaderboard"]
    assert t.call("get_stocking_results", {"unit_cost": 3})["money"]["unit_cost"] == 3


def test_tools_handle_bad_input(store):
    t = assistant.Tools(store)
    assert "error" in t.call("get_forecast", {"store": 99, "family": "DAIRY"})
    assert "error" in t.call("get_forecast", {"store": 1, "family": "DAIRY", "date": "2024-01-01"})
    assert "error" in t.call("get_upload_results", {})
    assert "error" in t.call("nope", {})
    assert "error" in t.call("get_forecast", {"wrong": 1})
    assert [c["ok"] for c in t.calls] == [False] * 5


def test_declarations_match_tools(store):
    names = {d["name"] for d in assistant.DECLARATIONS}
    assert names == set(assistant.Tools(store).registry())


def test_eval_scoring_flags_invented_numbers(store):
    case = next(c for c in evaluate.cases(store) if c.id == "store44_poultry")
    t = assistant.Tools(store)
    res = t.call("get_forecast", {"store": 44, "family": "POULTRY", "date": "2017-08-19"})
    d = res["days"][0]
    good = f"Forecast {d['forecast']:,.0f} units; stock to {d['range80'][1]:,.0f} for 80% cover."
    s = evaluate.score(case, good, t)
    assert s["routing"] and s["facts"] and s["grounded"]
    bad = evaluate.score(case, good + " Margins are 37,123 dollars.", t)
    assert not bad["grounded"] and 37123 in bad["ungrounded_numbers"]
    off = evaluate.score(
        next(c for c in evaluate.cases(store) if c.id == "off_topic"),
        "I can only help with forecasts.",
        assistant.Tools(store),
    )
    assert off["routing"] and off["facts"]


# ---- pre-publication review fixes ------------------------------------------
def test_dead_series_forecast_zero_and_wape_undefined(small_sample):
    df = small_sample.copy()
    sid = df["series_id"].unique()[0]
    last = pd.to_datetime(df.loc[df["sales"].notna(), "date"]).max()
    recent = (df["series_id"] == sid) & (pd.to_datetime(df["date"]) > last - pd.Timedelta(days=40))
    df.loc[recent & df["sales"].notna(), "sales"] = 0
    r = uf.run(_csv(df))
    fc = pd.DataFrame(r["forecast"])
    assert (fc.loc[fc["unique_id"] == sid, "yhat"] == 0).all()
    s = {x["unique_id"]: x for x in r["series"]}
    assert s[sid]["wape"] is None


def test_wape_is_undefined_without_sales():
    assert uf.wape([0, 0], [1, 2]) is None
    assert uf.wape([2, 2], [1, 3]) == pytest.approx(0.5)


def test_spoofed_forwarded_for_does_not_reset_rate_limit(monkeypatch):
    from promo_api import main

    lim = main.Limiter(per_window=2, window_s=600)
    monkeypatch.setattr(main, "upload_limiter", lim)
    codes = [
        client.post(
            "/api/forecast",
            files={"file": ("a.csv", b"x")},
            headers={"x-forwarded-for": f"10.0.0.{i}, 203.0.113.9"},
        ).status_code
        for i in range(4)
    ]
    assert codes[-1] == 429


def test_chat_rejects_arbitrary_upload_payload(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    big = {"summary": "x" * 10_000, "backtest": {}}
    assert client.post("/api/chat", json={"question": "hello", "upload": big}).status_code in (
        413,
        422,
    )
    bad = {"question": "hello", "upload": {"summary": {"n_series": 1}, "backtest": {}}}
    assert client.post("/api/chat", json=bad).status_code == 422


def test_chat_accepts_real_upload_result(small_sample, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = uf.run(_csv(small_sample))
    up = {"summary": r["summary"], "backtest": r["backtest"], "series": r["series"][:10]}
    # Valid payload gets past validation; with no key the assistant is unavailable (503).
    assert (
        client.post("/api/chat", json={"question": "how accurate?", "upload": up}).status_code
        == 503
    )


def test_oversized_body_rejected_before_parsing():
    resp = client.post(
        "/api/chat",
        content=b"{}",
        headers={"content-type": "application/json", "content-length": str(10**6)},
    )
    assert resp.status_code == 413


def test_tools_survive_non_string_family(store):
    t = assistant.Tools(store=store, upload=None)
    out = t.call("get_forecast", {"store": 1, "family": 5})
    assert "error" in out


# ---- document search (method questions) ------------------------------------
@pytest.mark.parametrize(
    "question, source",
    [
        ("How were the forecast ranges calibrated?", "Model card"),
        ("How were store closures handled?", "Data notes > Closures and openings"),
        ("Why is the promotion lift not causal?", "Model card > Promotion lift"),
        ("Is the raw Kaggle data published?", "Model card > Data"),
        ("Which models were compared?", "How it was chosen"),
    ],
)
def test_doc_search_finds_the_right_section(question, source):
    from promo_api import docsearch

    hits = docsearch.get_index().search(question)
    assert hits and any(source in p.source for _, p in hits)


@pytest.mark.parametrize(
    "question",
    [
        "Who funded this project?",
        "What learning rate did N-HiTS use?",
        "What is the capital of France?",
        "Which GPU did you train on?",
    ],
)
def test_doc_search_returns_nothing_when_not_covered(question):
    from promo_api import docsearch

    assert docsearch.get_index().search(question) == []


def test_doc_tool_returns_cited_passages_or_says_not_covered(store):
    t = assistant.Tools(store=store, upload=None)
    hit = t.call("search_project_docs", {"query": "How did you avoid leakage from oil prices?"})
    assert hit["passages"] and all(p["source"] and p["text"] for p in hit["passages"])
    miss = t.call("search_project_docs", {"query": "Who funded this project?"})
    assert miss["passages"] == [] and "do not answer" in miss["note"]


def test_upload_tool_reports_percent_and_separates_periods():
    from promo_api import assistant

    up = {
        "summary": {"n_series": 1, "forecast_units": 100.0},
        "backtest": {
            "model": {"wape": 0.119},
            "baseline": {"wape": 0.161},
            "coverage": {"80": 0.823},
        },
        "series": [
            {"unique_id": "A", "forecast": 50.4, "actual": 49.0, "wape": 0.1, "promo_days": 2}
        ],
    }
    out = assistant.Tools(store=None, upload=up).get_upload_results()
    bt = out["backtest_last_16_days"]
    assert bt["model_wape_pct"] == 11.9 and bt["baseline_wape_pct"] == 16.1
    assert bt["coverage_pct"]["80"] == 82.3
    s = out["largest_series"][0]
    assert s["forecast_next_16_days"] == 50 and s["backtest_actual_last_16_days"] == 49
    assert "same period" in out["note"]


def test_assistant_falls_back_to_next_model_on_quota(monkeypatch):
    from google.genai import errors

    from promo_api import assistant

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("PF_GEMINI_FALLBACKS", "fallback-a,fallback-b")
    tried = []

    def fake_turn(client, model, config, contents, tools, types):
        tried.append(model)
        if model != "fallback-b":
            raise errors.APIError(429, {"error": {"message": "quota"}})
        return {"text": "ok", "tools": [], "model": model}

    monkeypatch.setattr(assistant, "_turn", fake_turn)
    out = assistant.answer("q", [], assistant.Tools(store=None))
    assert out["model"] == "fallback-b" and tried == [
        assistant.DEFAULT_MODEL,
        "fallback-a",
        "fallback-b",
    ]

    def always_429(*a, **k):
        raise errors.APIError(429, {"error": {"message": "quota"}})

    monkeypatch.setattr(assistant, "_turn", always_429)
    import pytest

    with pytest.raises(assistant.AssistantUnavailable, match="free daily allowance"):
        assistant.answer("q", [], assistant.Tools(store=None))
