"""Database, Redis, and model metadata helpers for the metrics API."""

import json
import os
from pathlib import Path

import psycopg
import redis
from fastapi import HTTPException
from psycopg.rows import dict_row

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://mlops:mlops@localhost:5432/mlops")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "model_artifacts"))
WINDOWS = {"15m": "15 minutes", "1h": "1 hour", "6h": "6 hours", "24h": "24 hours", "7d": "7 days"}


def query(sql: str, params: tuple = ()) -> list[dict]:
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn: # type: ignore
        return conn.execute(sql, params).fetchall() # type: ignore


def load_meta() -> dict:
    p = MODEL_DIR / "metadata.json"
    return json.loads(p.read_text()) if p.exists() else {}


def parse_window(window: str) -> str:
    if window not in WINDOWS:
        raise HTTPException(400, f"window must be one of {list(WINDOWS)}")
    return WINDOWS[window]


def check_redis() -> tuple[bool, dict]:
    try:
        r = redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=2)
        return bool(r.ping()), r.hgetall("metrics:ingestor")
    except Exception:  # noqa: BLE001
        return False, {}


def get_live_prices_redis() -> dict[str, str]:
    try:
        r = redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=2)
        return r.hgetall("prices:live")
    except Exception:  # noqa: BLE001
        return {}
