import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.exchange.coinbase.com/products/{product_id}/candles"
DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_coinbase_candles(
    product_id: str = "BTC-USD",
    granularity: int = 300,  # 300s = 5-minute candles
    days: int = 30,
) -> pd.DataFrame:
    """Fetches historical OHLCV candles from Coinbase in 60-candle chunks."""
    end_time = datetime.now(UTC)
    start_time = end_time - timedelta(days=days)
    chunk_span = timedelta(seconds=granularity * 300)

    all_rows = []
    current_start = start_time

    print(f"Downloading {product_id} ({granularity}s) for the last {days} days...")

    while current_start < end_time:
        current_end = min(current_start + chunk_span, end_time)
        params = {
            "start": current_start.isoformat(),
            "end": current_end.isoformat(),
            "granularity": granularity,
        }

        resp = requests.get(BASE_URL.format(product_id=product_id), params=params, timeout=15)
        if resp.status_code == 429:
            print("Rate limited (429). Sleeping 2 seconds...")
            time.sleep(2)
            continue
        resp.raise_for_status()

        data = resp.json()
        if data:
            all_rows.extend(data)

        current_start = current_end
        time.sleep(0.35)  # rate limits

    # Coinbase returns: [timestamp, low, high, open, close, volume]
    df = pd.DataFrame(all_rows, columns=["timestamp", "low", "high", "open", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)

    # Deduplicate, sort chronologically, and reorder columns
    df = (
        df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)[["timestamp", "open", "high", "low", "close", "volume"]]
    )
    return df


if __name__ == "__main__":
    symbols = ["BTC-USD", "ETH-USD"]
    granularity = 60  # 1-minute candles
    days = 180         # 6 months of data

    for symbol in symbols:
        df = fetch_coinbase_candles(symbol, granularity=granularity, days=days)
        out_path = DATA_DIR / f"{symbol.lower().replace('-', '_')}_{granularity}s.parquet"
        df.to_parquet(out_path, index=False)
        print(f"Saved {len(df):,} rows to {out_path}")