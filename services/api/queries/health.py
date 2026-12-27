"""Health check query for Postgres, Redis, ingestor state, and active model metadata."""

from db import check_redis, load_meta, query


def get_health() -> dict:
    try:
        query("SELECT 1")
        pg_ok = True
    except Exception:  # noqa: BLE001
        pg_ok = False
    redis_ok, ingestor = check_redis()
    meta = load_meta()
    return {
        "status": "ok" if (pg_ok and redis_ok) else "degraded",
        "postgres": pg_ok,
        "redis": redis_ok,
        "ingestor": ingestor,
        "model": {k: meta.get(k) for k in ("version", "run_id", "trained_at")},
    }
