"""FastAPI backend: case-study results, upload forecasting and the grounded assistant.

Run locally:  uv run --extra api uvicorn promo_api.main:app --port 7860
"""

from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from promo_api import assistant
from promo_api.store import LEVELS, get_store


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader for local runs; real deployments use platform secrets."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv(Path(__file__).resolve().parents[2] / ".env")

app = FastAPI(title="Promo-aware demand forecasting API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o for o in os.environ.get("PF_CORS_ORIGINS", "http://localhost:5173").split(",") if o
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


MAX_BODY = {"/api/forecast": 21 * 1024 * 1024, "/api/chat": 64 * 1024}


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """Refuse oversized POST bodies from Content-Length, before anything is read."""
    limit = MAX_BODY.get(request.url.path)
    if request.method == "POST" and limit is not None:
        length = request.headers.get("content-length")
        if length is None or not length.isdigit():
            return JSONResponse({"detail": "Content-Length required."}, status_code=411)
        if int(length) > limit:
            return JSONResponse({"detail": "Request is too large."}, status_code=413)
    return await call_next(request)


# ---- rate limiting (in memory: one process on a small box) --------------------
class Limiter:
    def __init__(self, per_window: int, window_s: int):
        self.per_window, self.window_s = per_window, window_s
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= self.per_window:
                raise HTTPException(429, "Too many requests. Please wait a few minutes.")
            q.append(now)


upload_limiter = Limiter(per_window=6, window_s=600)
chat_limiter = Limiter(per_window=20, window_s=600)
_daily: dict = {"day": date.today(), "count": 0, "by_ip": {}}
_daily_lock = threading.Lock()
_upload_slot = asyncio.Semaphore(1)  # one model training at a time on a small CPU


def _client(request: Request) -> str:
    """Client address for rate limits.

    Behind the hosting proxy the *rightmost* X-Forwarded-For entry is the one the proxy
    added; entries to its left are whatever the client sent and cannot be trusted.
    """
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "?"


def _daily_cap(client: str) -> None:
    cap = int(os.environ.get("PF_CHAT_DAILY_CAP", "300"))
    per_ip = int(os.environ.get("PF_CHAT_DAILY_CAP_PER_IP", "40"))
    with _daily_lock:
        if _daily["day"] != date.today():
            _daily.update(day=date.today(), count=0, by_ip={})
        by_ip = _daily.setdefault("by_ip", {})
        if _daily["count"] >= cap:
            raise HTTPException(429, "The assistant has reached today's limit. Try again tomorrow.")
        if by_ip.get(client, 0) >= per_ip:
            raise HTTPException(429, "You have reached today's question limit. Try again tomorrow.")
        _daily["count"] += 1
        by_ip[client] = by_ip.get(client, 0) + 1


# ---- case study ---------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    s = get_store()
    return {
        "status": "ok",
        "git_commit": s.meta["git_commit"],
        "assistant": bool(os.environ.get("GEMINI_API_KEY")),
        "max_series": int(os.environ.get("PF_MAX_SERIES", "500")),
    }


@app.get("/api/catalog")
def catalog() -> dict:
    return get_store().catalog()


@app.get("/api/overview")
def overview() -> dict:
    return get_store().overview()


@app.get("/api/series")
def series(store: int = Query(..., ge=1), family: str = Query(..., min_length=2)) -> dict:
    try:
        return get_store().series(store, family.upper())
    except KeyError as err:
        raise HTTPException(404, f"No series for store {store}, family {family}") from err


@app.get("/api/promotions")
def promotions() -> dict:
    return get_store().promotions()


@app.get("/api/inventory")
def inventory(
    level: str = Query("0.80"),
    family: str = Query("GROCERY I"),
    unit_cost: float = Query(2.0, gt=0, le=10_000),
    holding_rate: float = Query(0.25, gt=0, le=1),
) -> dict:
    if level not in LEVELS:
        raise HTTPException(422, f"level must be one of {LEVELS}")
    try:
        return get_store().inventory(level, family.upper(), unit_cost, holding_rate)
    except KeyError as err:
        raise HTTPException(404, f"Unknown family {family}") from err


@app.get("/api/evidence")
def evidence() -> dict:
    return get_store().evidence()


# ---- try your data ------------------------------------------------------------
def _csv_response(df, name: str) -> StreamingResponse:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@app.get("/api/sample.csv")
def sample_csv() -> StreamingResponse:
    from promo_forecast.samplefile import make_sample

    return _csv_response(make_sample(), "sample_sales.csv")


@app.get("/api/template.csv")
def template_csv() -> StreamingResponse:
    import pandas as pd

    df = pd.DataFrame(
        {
            "date": ["2025-06-29", "2025-06-30", "2025-07-01"],
            "series_id": ["Store 1 | Dairy"] * 3,
            "sales": [120, 134, None],
            "on_promotion": [0, 2, 3],
        }
    )
    return _csv_response(df, "template.csv")


@app.post("/api/forecast")
async def forecast_upload(request: Request, file: Annotated[UploadFile, File()]) -> dict:
    from promo_forecast import userforecast as uf

    upload_limiter.check(_client(request))
    raw = await file.read(uf.MAX_BYTES + 1)
    if len(raw) > uf.MAX_BYTES:
        raise HTTPException(413, "File is over the 20 MB limit.")
    async with _upload_slot:
        try:
            return await run_in_threadpool(uf.run, raw)
        except uf.UploadError as err:
            raise HTTPException(422, {"issues": err.issues}) from err


# ---- assistant ----------------------------------------------------------------
class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    text: str = Field(max_length=4000)


class UploadSummaryIn(BaseModel):
    """What the browser may pass about its upload: numbers and short ids only."""

    model_config = ConfigDict(extra="ignore")
    n_series: int = Field(ge=0, le=500)
    history_start: str = Field(max_length=10)
    history_end: str = Field(max_length=10)
    forecast_start: str = Field(max_length=10)
    forecast_end: str = Field(max_length=10)
    forecast_units: float
    ranges: str = Field(pattern="^(pooled|promotion-aware)$")


class MetricIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    wape: float | None
    rmsle: float


class BacktestIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    window: list[str] = Field(max_length=2)
    model: MetricIn
    baseline: MetricIn
    coverage: dict[str, float] = Field(max_length=2)
    calibration_points: int = Field(ge=0)


class SeriesIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    unique_id: str = Field(max_length=64)
    wape: float | None
    actual: float
    forecast: float
    promo_days: int = Field(ge=0, le=16)


class UploadIn(BaseModel):
    summary: UploadSummaryIn
    backtest: BacktestIn
    series: list[SeriesIn] = Field(default_factory=list, max_length=10)


class ChatIn(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    upload: UploadIn | None = None


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request) -> dict:
    client = _client(request)
    chat_limiter.check(client)
    _daily_cap(client)
    upload = body.upload.model_dump() if body.upload else None
    tools = assistant.Tools(store=get_store(), upload=upload)
    try:
        return await run_in_threadpool(
            assistant.answer, body.question, [t.model_dump() for t in body.history], tools
        )
    except assistant.AssistantUnavailable as err:
        raise HTTPException(503, str(err)) from err
