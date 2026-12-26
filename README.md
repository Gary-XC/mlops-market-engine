# MLOps Live Crypto Pipeline

A production-style end-to-end MLOps pipeline with CI/CD artifact deployment, hot-reloading inference.


## Architecture

```text
+-----------------------------------+       +-------------------------------+
|   OFFLINE TRAINING WORKSTATION    |       |        GITHUB ACTIONS         |
|                                   |  git  |  deploy-model.yml             |
|  Coinbase Parquet (BTC/ETH 1m)    | push  |  1. Smoke test model.txt +    |
|    -> shared/features.py          | ----> |     metadata.json schema      |
|    -> train_baseline.py (EMA)     |       |  2. Atomic SCP deploy to      |
|    -> train_lgbm.py (walk-fwd)    |       |     server model_artifacts/   |
|    -> MLflow SQLite               |       +---------------+---------------+
|    -> export_champion.py          |                       | SSH
+-----------------------------------+                       v
+---------------------------------------------------------------------------+
|              Linux SERVER (Docker Compose Stack)                          |
|                                                                           |
|  Coinbase Public WS -----> [ingestor] -----> [Redis Streams: bars:1m]     |
|   (BTC-USD, ETH-USD)        1m OHLCV                                      |
|                                                       |                   |
|                                                       v (cg:inference)    |
|  model_artifacts/ (ro, hot-reload on mtime) ---> [inference]              |
|                                                   - shared/features.py    |
|                                                   - lgbm_champion vs EMA  |
|                                                   - Mock Broker (0.1% fee)|
|                                                   - perf_counter_ns + |z| |
|                                                       |                   |
|                                                       v                   |
|  Caddy + Cloudflare Tunnel ---> [api :8000] <--- [PostgreSQL 16 (tuned)]  |
|    (existing host proxy)        1 worker +       bars_1m, predictions,    |
|                                 index.html       trades, equity_snapshots |
+---------------------------------------------------------------------------+
```

## Repository Layout

```text
├── .github/workflows/deploy-model.yml   # Smoke test & atomic SCP deploy to server
├── shared/features.py                   # Single source of truth (return_1m, rel_range, gap)
├── training/                            # Runs locally on workstation
│   ├── download_data.py                 # Fetches historical Coinbase 1m OHLCV Parquet
│   ├── train_baseline.py                # EMA(12/26) baseline backtest -> MLflow SQLite
│   ├── train_lgbm.py                    # 3-fold walk-forward LightGBM (5-bar purge gap)
│   └── export_champion.py               # Exports @champion -> model_artifacts/
├── services/
│   ├── ingestor/                        # Coinbase WS + backoff -> Redis Streams
│   ├── inference/                       # Consumer group, hot-reload, dual strategies, broker
│   └── api/                             # Read-only FastAPI metrics API (1 worker)
├── frontend/index.html                  # Single-file dark dashboard (Tailwind + Chart.js)
├── model_artifacts/                     # model.txt + metadata.json (mounted :ro)
└── docker-compose.yml
```

## Dataset

Historical Coinbase 1-minute Parquet files (`btc_usd_60s.parquet`, `eth_usd_60s.parquet`) live in `data/raw/` (or `training/data/`, both gitignored). (Coinbase was chosen over Binance, since Binance is not available in Canada)

```bash
# Optional: refresh historical Coinbase candles (chosen over Binance for Canada availability)
python training/download_data.py

# 1. Run EMA(12/26) baseline & log to local sqlite:///mlflow.db
python training/train_baseline.py

# 2. Train walk-forward LightGBM (5-bar gap, no leakage) & register @champion
python training/train_lgbm.py

# 3. Export model_artifacts/model.txt + model_artifacts/metadata.json
python training/export_champion.py
```

Pushing updated files under `model_artifacts/**` to `main` triggers `.github/workflows/deploy-model.yml` to validate the model and atomically replace it on the server. `services/inference` watches `model.txt` `mtime` and hot-reloads in memory with zero dropped bars.

## Model Deployment

### Start the Stack

```bash
git clone https://github.com/Gary-XC/mlops-market-engine.git
cd mlops-market-engine
docker compose up -d --build
```

The API binds to `127.0.0.1:8000` (serving both `/api/*` and the dashboard at `/`).
