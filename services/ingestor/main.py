"""Coinbase Advanced Trade public WebSocket loop with exponential backoff."""

import asyncio
import json
import logging
import os
import time
from datetime import UTC, datetime

import redis
import websockets
from bars import SYMBOLS, flush_expired, parse_ts, update_bar
from publisher import push_bar, set_metrics

WS_URL = "wss://advanced-trade-ws.coinbase.com"
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingestor")


async def stream_forever():
    r = redis.from_url(REDIS_URL, decode_responses=True)
    open_bars, last_vol, backoff, last_tick = {}, {}, 1, ""

    while True:
        try:
            async with websockets.connect(WS_URL, ping_interval=20, ping_timeout=20) as ws:
                for ch in ("ticker", "heartbeats"):
                    await ws.send(json.dumps({"type": "subscribe", "product_ids": SYMBOLS, "channel": ch}))
                backoff, count, win_start = 1, 0, time.monotonic()
                set_metrics(r, "connected", last_tick, 0.0)

                async for raw in ws:
                    msg = json.loads(raw)
                    ts, count = parse_ts(msg.get("timestamp")), count + 1
                    if msg.get("channel") == "ticker":
                        last_tick = datetime.fromtimestamp(ts, tz=UTC).isoformat()
                        for ev in msg.get("events", []):
                            for t in ev.get("tickers", []):
                                if done := update_bar(t, ts, open_bars, last_vol):
                                    push_bar(r, done)

                    for bar in flush_expired(open_bars, ts):
                        push_bar(r, bar)

                    if (dt := time.monotonic() - win_start) >= 1.0:
                        live_prices = {sym: bar["close"] for sym, bar in open_bars.items()}
                        set_metrics(r, "connected", last_tick, count / dt, live_prices)
                        count, win_start = 0, time.monotonic()
        except Exception as exc:  # noqa: BLE001
            log.warning("WS error (%s); retrying in %ds", exc, backoff)
            try:
                set_metrics(r, "reconnecting", last_tick, 0.0)
            except Exception:  # noqa: BLE001, S110
                pass
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


if __name__ == "__main__":
    asyncio.run(stream_forever())
