"""Per-bar inference pipeline: features -> dual strategies -> mock broker -> Postgres."""

import logging
import time

from broker import EmaTracker
from db import insert_row
from evaluator import evaluate_matured
from model_loader import ModelReloader

from shared.features import compute_features

log = logging.getLogger("inference")


def parse_bar(fields: dict) -> dict:
    bar = {k: float(fields[k]) for k in ("open", "high", "low", "close", "volume")}
    return bar | {"symbol": fields["symbol"], "bar_ts": fields["bar_ts"], "emitted_ns": int(fields.get("emitted_ns", time.time_ns()))}


def process_bar(bar: dict, conn, loader: ModelReloader, ema: EmaTracker, brokers: dict, prev_close: dict):
    loader.maybe_reload()
    cur = insert_row(conn, "bars_1m", {k: bar[k] for k in ("symbol", "bar_ts", "open", "high", "low", "close", "volume")}, "ON CONFLICT (symbol, bar_ts) DO NOTHING")
    if cur.rowcount == 0:
        conn.commit()
        return
    sym, close, bar_ts = bar["symbol"], bar["close"], bar["bar_ts"]
    evaluate_matured(conn, symbol=sym, target_ts=bar_ts)

    if sym not in prev_close:
        ema.update(sym, close)
        prev_close[sym] = close
        conn.commit()
        return

    ingestion_ms = max(0.0, (time.time_ns() - bar["emitted_ns"]) / 1e6)
    t0 = time.perf_counter_ns()
    feats = compute_features(bar, prev_close[sym])
    t1 = time.perf_counter_ns()

    prob_up = loader.predict(feats)
    lgbm_sig, ema_sig = int(prob_up >= 0.5), ema.update(sym, close)
    t2 = time.perf_counter_ns()

    z = loader.drift_zscores(feats)
    for name, sig in (("lgbm_champion", lgbm_sig), ("ema_baseline", ema_sig), ("buy_and_hold", 1)):
        if trade := brokers[name].on_signal(sym, close, sig, bar_ts):
            insert_row(conn, "trades", trade)
        insert_row(conn, "equity_snapshots", brokers[name].snapshot(bar_ts))

    e2e_ms = ingestion_ms + (time.perf_counter_ns() - t0) / 1e6
    insert_row(conn, "predictions", {
        "symbol": sym, "bar_ts": bar_ts, "model_version": str(loader.meta.get("version", "unknown")),
        "prob_up": prob_up, "signal": lgbm_sig, **feats,
        **{f"z_{k}": v for k, v in z.items()},
        "ingestion_ms": ingestion_ms, "feature_ms": (t1 - t0) / 1e6,
        "inference_ms": (t2 - t1) / 1e6, "total_e2e_ms": e2e_ms,
    })
    prev_close[sym] = close
    conn.commit()
    log.info("Scored %s p=%.4f sig=%d e2e=%.2fms", sym, prob_up, lgbm_sig, e2e_ms)
