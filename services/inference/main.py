"""Redis Consumer Group entrypoint for live inference."""

import logging
import os

import psycopg
import redis
from broker import EmaTracker, MockBroker
from db import init_db, load_recent_closes
from evaluator import evaluate_matured
from model_loader import ModelReloader
from pipeline import parse_bar, process_bar

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://mlops:mlops@localhost:5432/mlops")
MODEL_DIR = os.getenv("MODEL_DIR", "model_artifacts")
STREAM, GROUP, CONSUMER = "stream:bars:1m", "cg:inference", "worker-1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main():
    conn = psycopg.connect(DATABASE_URL)
    init_db(conn)
    evaluate_matured(conn)
    conn.commit()
    r = redis.from_url(REDIS_URL, decode_responses=True)
    try:
        r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except redis.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise

    loader, ema, prev_close = ModelReloader(MODEL_DIR), EmaTracker(), {}
    for sym, closes in load_recent_closes(conn).items():
        for c in closes:
            ema.update(sym, c)
        prev_close[sym] = closes[-1]

    brokers = {s: MockBroker(s) for s in ("lgbm_champion", "ema_baseline", "buy_and_hold")}
    while True:
        for _, entries in r.xreadgroup(GROUP, CONSUMER, {STREAM: ">"}, count=10, block=2000) or []:
            for msg_id, fields in entries: # type: ignore
                process_bar(parse_bar(fields), conn, loader, ema, brokers, prev_close)
                r.xack(STREAM, GROUP, msg_id)


if __name__ == "__main__":
    main()
