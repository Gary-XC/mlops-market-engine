"""Read-only metric queries for health, latency, drift, strategies, and trades."""

from db import check_redis, get_live_prices_redis, load_meta, parse_window, query

STAGES = ("ingestion_ms", "feature_ms", "inference_ms", "total_e2e_ms")
FEATURES = ("return_1m", "rel_range", "gap")
STRATEGIES = ("lgbm_champion", "ema_baseline", "buy_and_hold")
SYMBOLS = ("BTC-USD", "ETH-USD")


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
        "postgres": pg_ok, "redis": redis_ok, "ingestor": ingestor,
        "model": {k: meta.get(k) for k in ("version", "run_id", "trained_at")},
    }


def get_latency(window: str) -> dict:
    cols = ", ".join(f"PERCENTILE_CONT(ARRAY[0.5,0.95,0.99]) WITHIN GROUP (ORDER BY {s}) AS {s}" for s in STAGES)
    row = query(f"SELECT COUNT(*) AS n, {cols} FROM predictions WHERE created_at >= NOW() - %s::interval", (parse_window(window),))[0]
    stages = {s: {k: round(float(v), 3) for k, v in zip(("p50", "p95", "p99"), row[s] or (0, 0, 0))} for s in STAGES}
    return {"window": window, "samples": int(row["n"]), "stages": stages}


def get_drift(window: str) -> dict:
    aggs = ", ".join(f"AVG({f}) AS m_{f}, AVG(ABS(z_{f})) AS az_{f}, MAX(ABS(z_{f})) AS mz_{f}" for f in FEATURES)
    row = query(f"SELECT COUNT(*) AS n, {aggs} FROM predictions WHERE created_at >= NOW() - %s::interval", (parse_window(window),))[0]
    stats = load_meta().get("feature_stats", {})
    features = {}
    for f in FEATURES:
        az = float(row[f"az_{f}"] or 0.0)
        features[f] = {
            "live_mean": float(row[f"m_{f}"] or 0.0),
            "train_mean": float(stats.get(f, {}).get("mean", 0.0)),
            "train_std": float(stats.get(f, {}).get("std", 0.0)),
            "mean_abs_z": round(az, 3), "max_abs_z": round(float(row[f"mz_{f}"] or 0.0), 3),
            "status": "drift" if az >= 3.0 else ("warning" if az >= 2.0 else "normal"),
        }
    return {"window": window, "samples": int(row["n"]), "features": features}


def get_strategies_summary() -> dict:
    t_rows = query(
        "SELECT strategy, COUNT(*) AS trades, COUNT(*) FILTER (WHERE side='SELL') AS sells, "
        "COUNT(*) FILTER (WHERE side='SELL' AND realized_pnl > 0) AS wins FROM trades GROUP BY strategy"
    )
    t_map = {r["strategy"]: r for r in t_rows}
    out = {}
    for strat in STRATEGIES:
        snaps = list(reversed(query(
            "SELECT bar_ts, equity, cash, realized_pnl, unrealized_pnl FROM equity_snapshots "
            "WHERE strategy = %s ORDER BY bar_ts DESC, id DESC LIMIT 240", (strat,),
        )))
        peak, max_dd = 10_000.0, 0.0
        for s in snaps:
            peak = max(peak, float(s["equity"]))
            max_dd = max(max_dd, (peak - float(s["equity"])) / peak if peak > 0 else 0.0)
        last = snaps[-1] if snaps else {"equity": 10_000.0, "cash": 10_000.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0}
        ts = t_map.get(strat, {"trades": 0, "sells": 0, "wins": 0})
        out[strat] = {
            "equity": round(float(last["equity"]), 2),
            "return_pct": round((float(last["equity"]) / 10_000.0 - 1.0) * 100.0, 3),
            "cash": round(float(last["cash"]), 2),
            "realized_pnl": round(float(last["realized_pnl"]), 2),
            "unrealized_pnl": round(float(last["unrealized_pnl"]), 2),
            "max_drawdown_pct": round(max_dd * 100.0, 3),
            "trades": int(ts["trades"]),
            "win_rate_pct": round(ts["wins"] / ts["sells"] * 100.0, 2) if ts["sells"] else 0.0,
            "curve": [{"t": s["bar_ts"].isoformat(), "y": round(float(s["equity"]), 2)} for s in snaps],
        }
    return {"strategies": out}


def get_trades(limit: int) -> dict:
    rows = query(
        "SELECT id, strategy, symbol, side, price, qty, fee, realized_pnl, bar_ts "
        "FROM trades ORDER BY bar_ts DESC, id DESC LIMIT %s", (limit,),
    )
    return {"trades": [{**r, "bar_ts": r["bar_ts"].isoformat()} for r in rows]}


def get_prices(limit: int = 5) -> dict:
    redis_prices = get_live_prices_redis()
    live_ts = redis_prices.get("ts")
    symbols: dict[str, dict] = {}
    for sym in SYMBOLS:
        rows = query(
            """
            SELECT b.bar_ts, b.open, b.high, b.low, b.close, b.volume,
                   p.prob_up, p.signal, p.return_1m
            FROM bars_1m b
            LEFT JOIN LATERAL (
                SELECT prob_up, signal, return_1m
                FROM predictions p
                WHERE p.symbol = b.symbol AND p.bar_ts = b.bar_ts
                ORDER BY p.id DESC
                LIMIT 1
            ) p ON TRUE
            WHERE b.symbol = %s
            ORDER BY b.bar_ts DESC
            LIMIT %s
            """,
            (sym, limit),
        )
        bars = [
            {
                "bar_ts": r["bar_ts"].isoformat(),
                "open": round(float(r["open"]), 2),
                "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2),
                "close": round(float(r["close"]), 2),
                "volume": round(float(r["volume"]), 5),
                "return_1m": float(r["return_1m"]) if r["return_1m"] is not None else None,
                "prob_up": round(float(r["prob_up"]), 4) if r["prob_up"] is not None else None,
                "signal": int(r["signal"]) if r["signal"] is not None else None,
            }
            for r in rows
        ]
        raw_live = redis_prices.get(sym)
        live_price = round(float(raw_live), 2) if raw_live is not None else (bars[0]["close"] if bars else None)
        symbols[sym] = {
            "live_price": live_price,
            "live_ts": live_ts or (bars[0]["bar_ts"] if bars else None),
            "bars": bars,
        }
    return {"symbols": symbols}
