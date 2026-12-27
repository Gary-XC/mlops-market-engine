"""PostgreSQL schema, warm-start loader, and compact row writer."""

from collections import defaultdict

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bars_1m (
    id BIGSERIAL PRIMARY KEY, symbol TEXT NOT NULL, bar_ts TIMESTAMPTZ NOT NULL,
    open DOUBLE PRECISION NOT NULL, high DOUBLE PRECISION NOT NULL,
    low DOUBLE PRECISION NOT NULL, close DOUBLE PRECISION NOT NULL,
    volume DOUBLE PRECISION NOT NULL, UNIQUE (symbol, bar_ts)
);
CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY, symbol TEXT NOT NULL, bar_ts TIMESTAMPTZ NOT NULL,
    model_version TEXT NOT NULL, prob_up DOUBLE PRECISION NOT NULL, signal INTEGER NOT NULL,
    return_1m DOUBLE PRECISION NOT NULL, rel_range DOUBLE PRECISION NOT NULL, gap DOUBLE PRECISION NOT NULL,
    z_return_1m DOUBLE PRECISION NOT NULL, z_rel_range DOUBLE PRECISION NOT NULL, z_gap DOUBLE PRECISION NOT NULL,
    ingestion_ms DOUBLE PRECISION NOT NULL, feature_ms DOUBLE PRECISION NOT NULL,
    inference_ms DOUBLE PRECISION NOT NULL, total_e2e_ms DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS trades (
    id BIGSERIAL PRIMARY KEY, strategy TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
    price DOUBLE PRECISION NOT NULL, qty DOUBLE PRECISION NOT NULL, fee DOUBLE PRECISION NOT NULL,
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0, bar_ts TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS equity_snapshots (
    id BIGSERIAL PRIMARY KEY, strategy TEXT NOT NULL, bar_ts TIMESTAMPTZ NOT NULL,
    equity DOUBLE PRECISION NOT NULL, cash DOUBLE PRECISION NOT NULL,
    realized_pnl DOUBLE PRECISION NOT NULL, unrealized_pnl DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS prediction_evaluations (
    id BIGSERIAL PRIMARY KEY,
    prediction_id BIGINT NOT NULL UNIQUE REFERENCES predictions(id) ON DELETE CASCADE,
    symbol TEXT NOT NULL,
    bar_ts TIMESTAMPTZ NOT NULL,
    target_ts TIMESTAMPTZ NOT NULL,
    model_version TEXT NOT NULL,
    prob_up DOUBLE PRECISION NOT NULL,
    predicted_label INTEGER NOT NULL,
    entry_close DOUBLE PRECISION NOT NULL,
    target_close DOUBLE PRECISION NOT NULL,
    actual_return_5m DOUBLE PRECISION NOT NULL,
    actual_label INTEGER NOT NULL,
    is_correct INTEGER NOT NULL,
    brier_score DOUBLE PRECISION NOT NULL,
    total_e2e_ms DOUBLE PRECISION NOT NULL,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_sym_bar ON predictions (symbol, bar_ts DESC);
CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades (bar_ts DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_equity_strat_ts ON equity_snapshots (strategy, bar_ts DESC);
CREATE INDEX IF NOT EXISTS idx_eval_target_ts ON prediction_evaluations (target_ts DESC);
CREATE INDEX IF NOT EXISTS idx_eval_bar_ts ON prediction_evaluations (bar_ts DESC);
"""


def init_db(conn):
    conn.execute(SCHEMA_SQL)
    conn.commit()


def load_recent_closes(conn, limit: int = 60) -> dict[str, list[float]]:
    rows = conn.execute(
        """
        SELECT symbol, close FROM (
            SELECT symbol, close, bar_ts,
                   ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY bar_ts DESC) AS rn
            FROM bars_1m
        ) t WHERE rn <= %s ORDER BY bar_ts ASC
        """,
        (limit,),
    ).fetchall()
    out: dict[str, list[float]] = defaultdict(list)
    for sym, close in rows:
        out[sym].append(float(close))
    return dict(out)


def insert_row(conn, table: str, row: dict, on_conflict: str = ""):
    cols = ", ".join(row)
    vals = ", ".join(f"%({k})s" for k in row)
    return conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({vals}) {on_conflict}", row)
