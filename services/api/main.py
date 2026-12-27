"""Read-only FastAPI metrics API (1 worker) for the live MLOps dashboard."""

from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from queries import (
    get_drift,
    get_evaluation,
    get_health,
    get_latency,
    get_prices,
    get_strategies_summary,
    get_trades,
)

FRONTEND_HTML = next((p for p in (Path("/app/frontend/index.html"), Path("frontend/index.html")) if p.exists()), None)

app = FastAPI(title="MLOps Crypto Live API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_HTML) if FRONTEND_HTML else {"service": "mlops-crypto-live-api"}


@app.get("/api/health")
def health():
    return get_health()


@app.get("/api/metrics/latency")
def latency(window: str = "1h"):
    return get_latency(window)


@app.get("/api/metrics/drift")
def drift(window: str = "24h"):
    return get_drift(window)


@app.get("/api/metrics/evaluation")
def evaluation(window: str = "24h"):
    return get_evaluation(window)


@app.get("/api/strategies/summary")
def strategies_summary():
    return get_strategies_summary()


@app.get("/api/trades")
def trades(limit: int = Query(10, ge=1, le=200)):
    return get_trades(limit)


@app.get("/api/prices")
def prices(limit: int = Query(5, ge=1, le=50)):
    return get_prices(limit)
