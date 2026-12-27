"""Live spot prices (Redis) and recent scored 1-minute bars (Postgres) per symbol."""

from db import get_live_prices_redis, query

SYMBOLS = ("BTC-USD", "ETH-USD")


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
