"""Pipeline stage latency percentile queries (p50, p95, p99)."""

from db import parse_window, query

STAGES = ("ingestion_ms", "feature_ms", "inference_ms", "total_e2e_ms")


def get_latency(window: str) -> dict:
    cols = ", ".join(
        f"PERCENTILE_CONT(ARRAY[0.5,0.95,0.99]) WITHIN GROUP (ORDER BY {s}) AS {s}" for s in STAGES
    )
    row = query(
        f"SELECT COUNT(*) AS n, {cols} FROM predictions WHERE created_at >= NOW() - %s::interval",
        (parse_window(window),),
    )[0]
    stages = {
        s: {k: round(float(v), 3) for k, v in zip(("p50", "p95", "p99"), row[s] or (0, 0, 0))}
        for s in STAGES
    }
    return {"window": window, "samples": int(row["n"]), "stages": stages}
