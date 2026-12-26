"""Simple EMA crossover baseline backtest logged to local MLflow SQLite."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "crypto-live-mlops"
FAST_SPAN = 12
SLOW_SPAN = 26
FEE_RATE = 0.001
BARS_PER_YEAR = 365 * 24 * 60


def load_parquet_data() -> dict[str, pd.DataFrame]:
    """Load 1m OHLCV Parquet files from training/data/ or fallback data/raw/."""
    for folder in (Path("training/data"), Path("data/raw")):
        files = sorted(folder.glob("*_60s.parquet"))
        if files:
            data = {}
            for path in files:
                symbol = path.stem.replace("_60s", "").replace("_", "-").upper()
                df = pd.read_parquet(path).sort_values("timestamp").reset_index(drop=True)
                data[symbol] = df
            return data
    raise FileNotFoundError("No *_60s.parquet files found in training/data/ or data/raw/")


def compute_trade_returns(close: pd.Series, signal: pd.Series, fee: float) -> list[float]:
    """Compute net returns for each completed long round-trip trade."""
    prices = close.to_numpy()
    sigs = signal.to_numpy()
    returns, entry_price = [], None

    for i in range(len(sigs)):
        if sigs[i] == 1 and entry_price is None:
            entry_price = prices[i]
        elif sigs[i] == 0 and entry_price is not None:
            net = (prices[i] * (1.0 - fee)) / (entry_price * (1.0 + fee)) - 1.0
            returns.append(float(net))
            entry_price = None
    return returns


def backtest_ema(df: pd.DataFrame, fast_span: int, slow_span: int, fee: float):
    """Run causal EMA crossover backtest on a single symbol's 1m bars."""
    ema_fast = df["close"].ewm(span=fast_span, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow_span, adjust=False).mean()
    signal = (ema_fast > ema_slow).astype(int)

    pos = signal.shift(1).fillna(0)
    bar_ret = df["close"].pct_change().fillna(0)
    turnover = pos.diff().abs().fillna(0)
    net_ret = pos * bar_ret - turnover * fee

    trade_rets = compute_trade_returns(df["close"], signal, fee)
    return pd.Series(net_ret.to_numpy(), index=df["timestamp"]), trade_rets


def summarize(port_ret: pd.Series, trade_rets: list[float]) -> dict[str, float]:
    """Calculate win rate, annualized Sharpe, max drawdown, and total return."""
    equity = (1.0 + port_ret).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    std = float(port_ret.std())
    sharpe = float(port_ret.mean() / std * np.sqrt(BARS_PER_YEAR)) if std > 0 else 0.0
    win_rate = sum(r > 0 for r in trade_rets) / len(trade_rets) if trade_rets else 0.0

    return {
        "win_rate": round(win_rate, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(abs(float(drawdown.min())), 6),
        "total_return": round(float(equity.iloc[-1] - 1.0), 6),
        "num_trades": float(len(trade_rets)),
    }


def main():
    data = load_parquet_data()
    per_symbol_ret = {}
    all_trades: list[float] = []

    for symbol, df in data.items():
        ret_series, trades = backtest_ema(df, FAST_SPAN, SLOW_SPAN, FEE_RATE)
        per_symbol_ret[symbol] = ret_series
        all_trades.extend(trades)

    port_ret = pd.DataFrame(per_symbol_ret).fillna(0.0).mean(axis=1)
    metrics = summarize(port_ret, all_trades)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="ema_baseline") as run:
        mlflow.log_params(
            {
                "strategy": "ema_baseline",
                "fast_span": FAST_SPAN,
                "slow_span": SLOW_SPAN,
                "fee_rate": FEE_RATE,
                "symbols": ",".join(sorted(data)),
                "rows_per_symbol": len(next(iter(data.values()))),
            }
        )
        mlflow.log_metrics(metrics)
        print(f"Logged ema_baseline run_id={run.info.run_id}")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
