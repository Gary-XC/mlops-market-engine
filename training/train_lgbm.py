"""Walk-forward LightGBM trainer with 5-bar purge gap and MLflow @champion registration."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from shared.features import FEATURE_NAMES, compute_features_df
from training.train_baseline import (
    EXPERIMENT,
    FEE_RATE,
    TRACKING_URI,
    compute_trade_returns,
    load_parquet_data,
    summarize,
)

MODEL_NAME = "lgbm_crypto_direction"
HORIZON, GAP_BARS, N_SPLITS, NUM_ROUNDS = 5, 5, 3, 100
PARAMS = {
    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
    "num_leaves": 15, "min_child_samples": 100, "verbose": -1, "seed": 42,
}


def build_dataset() -> pd.DataFrame:
    frames = []
    for symbol, df in load_parquet_data().items():
        feats = compute_features_df(df)
        target = (df["close"].shift(-HORIZON) > df["close"]).astype(float)
        target.iloc[-HORIZON:] = float("nan")
        out = pd.concat([df[["timestamp", "close"]], feats, target.rename("target")], axis=1)
        out["symbol"] = symbol
        frames.append(out.dropna())
    return pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def walk_forward_eval(df: pd.DataFrame) -> dict[str, float]:
    ts = df["timestamp"].sort_values().unique()
    block, gap = len(ts) // (N_SPLITS + 2), pd.Timedelta(minutes=GAP_BARS)
    oos = []

    for k in range(N_SPLITS):
        t_end = ts[(k + 2) * block - 1]
        v_end = ts[min((k + 3) * block - 1, len(ts) - 1)]
        tr = df[df["timestamp"] <= t_end]
        va = df[(df["timestamp"] >= t_end + gap) & (df["timestamp"] <= v_end)].copy()
        assert va["timestamp"].min() - tr["timestamp"].max() >= gap

        model = lgb.train(PARAMS, lgb.Dataset(tr[FEATURE_NAMES], tr["target"]), NUM_ROUNDS)
        va["signal"] = (model.predict(va[FEATURE_NAMES]) >= 0.5).astype(int) # type: ignore
        oos.append(va)

    oos_df = pd.concat(oos, ignore_index=True)
    rets, trades = {}, []
    for sym, g in oos_df.groupby("symbol"):
        g = g.sort_values("timestamp")
        pos = g["signal"].shift(1).fillna(0)
        net = pos * g["close"].pct_change().fillna(0) - pos.diff().abs().fillna(0) * FEE_RATE
        rets[sym] = pd.Series(net.to_numpy(), index=g["timestamp"])
        trades.extend(compute_trade_returns(g["close"], g["signal"], FEE_RATE))

    metrics = summarize(pd.DataFrame(rets).fillna(0.0).mean(axis=1), trades)
    metrics["val_accuracy"] = round(float((oos_df["signal"] == oos_df["target"]).mean()), 6)
    return metrics


def main():
    df = build_dataset()
    metrics = walk_forward_eval(df)

    booster = lgb.train(PARAMS, lgb.Dataset(df[FEATURE_NAMES], df["target"]), NUM_ROUNDS)
    stats = {c: {"mean": float(df[c].mean()), "std": float(df[c].std())} for c in FEATURE_NAMES}

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="lgbm_walk_forward") as run:
        mlflow.log_params({**PARAMS, "num_rounds": NUM_ROUNDS, "horizon": HORIZON, "gap": GAP_BARS, "n_splits": N_SPLITS})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(stats, "feature_stats.json")
        info = mlflow.lightgbm.log_model(booster, name="model", registered_model_name=MODEL_NAME) # type: ignore

    MlflowClient(TRACKING_URI).set_registered_model_alias(MODEL_NAME, "champion", info.registered_model_version) # type: ignore
    print(f"Registered {MODEL_NAME} v{info.registered_model_version} @champion (run={run.info.run_id}): {metrics}")


if __name__ == "__main__":
    main()
