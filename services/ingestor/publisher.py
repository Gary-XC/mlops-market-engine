"""Redis Streams bar publisher and ingestor health metrics updater."""

import logging
import time
from datetime import UTC, datetime

import redis

STREAM_KEY = "stream:bars:1m"
STREAM_MAXLEN = 2000
METRICS_KEY = "metrics:ingestor"
PRICES_KEY = "prices:live"

log = logging.getLogger("ingestor")


def push_bar(r: redis.Redis, bar: dict):
    bar_ts = datetime.fromtimestamp(bar["minute"], tz=UTC).isoformat()
    payload = {k: str(bar[k]) for k in ("symbol", "open", "high", "low", "close", "volume")}
    payload.update({"bar_ts": bar_ts, "emitted_ns": str(time.time_ns())})
    r.xadd(STREAM_KEY, payload, maxlen=STREAM_MAXLEN, approximate=True) # type: ignore
    log.info("Bar %s %s close=%.2f", bar["symbol"], bar_ts, bar["close"])


def set_metrics(r: redis.Redis, state: str, last_tick_ts: str, rate: float, live_prices: dict[str, float] | None = None):
    r.hset(
        METRICS_KEY,
        mapping={"ws_state": state, "last_tick_ts": last_tick_ts, "msgs_per_sec": f"{rate:.2f}"},
    )
    if live_prices:
        mapping = {sym: f"{price:.8f}" for sym, price in live_prices.items()}
        if last_tick_ts:
            mapping["ts"] = last_tick_ts
        r.hset(PRICES_KEY, mapping=mapping)
