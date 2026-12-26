"""1-minute OHLCV bar aggregation from raw Coinbase ticker messages."""

import time
from datetime import datetime

SYMBOLS = ["BTC-USD", "ETH-USD"]


def parse_ts(raw: str | None) -> float:
    try:
        return datetime.fromisoformat(raw or "").timestamp()
    except ValueError:
        return time.time()


def update_bar(ticker: dict, ts: float, open_bars: dict, last_vol: dict) -> dict | None:
    """Fold a ticker event into the active 1m bar; emit the previous bar on rollover."""
    sym = ticker.get("product_id")
    if sym not in SYMBOLS or "price" not in ticker:
        return None

    price, minute = float(ticker["price"]), int(ts // 60) * 60
    v24 = float(ticker["volume_24_h"]) if "volume_24_h" in ticker else None
    dv = max(0.0, v24 - last_vol.get(sym, v24)) if v24 is not None else 0.0
    if v24 is not None:
        last_vol[sym] = v24

    cur = open_bars.get(sym)
    if cur and minute < cur["minute"]:
        return None
    if not cur or minute > cur["minute"]:
        open_bars[sym] = {
            "symbol": sym, "minute": minute,
            "open": price, "high": price, "low": price, "close": price, "volume": dv,
        }
        return cur

    cur["high"] = max(cur["high"], price)
    cur["low"] = min(cur["low"], price)
    cur["close"] = price
    cur["volume"] += dv
    return None


def flush_expired(open_bars: dict, now_ts: float) -> list[dict]:
    """Pop and return any open bars whose minute has already ended."""
    now_min = int(now_ts // 60) * 60
    expired = [sym for sym, bar in open_bars.items() if bar["minute"] < now_min]
    return [open_bars.pop(sym) for sym in expired]
