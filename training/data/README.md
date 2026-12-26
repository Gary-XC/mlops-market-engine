# Historical Market Data

Training scripts load 1-minute OHLCV Coinbase Parquet files (`btc_usd_60s.parquet`, `eth_usd_60s.parquet`) with columns:

`timestamp, open, high, low, close, volume`

## How Data Is Loaded

1. Generate or refresh local Parquet files with `python training/download_data.py` (writes to `data/raw/`).
2. Place Parquet files in `training/data/` or keep them in `data/raw/` (both are gitignored).
3. Training scripts automatically check `training/data/` first and fall back to `data/raw/`.
