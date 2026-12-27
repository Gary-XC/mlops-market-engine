"""Lightweight 5-minute horizon ground-truth evaluator.

Compares predictions logged at t against actual 5-minute future closes at t + 5m
(matching the training target: close[t+5] > close[t]) and persists scored rows
into prediction_evaluations for rolling accuracy, precision/recall, F1, Brier
calibration, confusion matrix, and accuracy-vs-latency tracking.
"""

import logging

log = logging.getLogger("evaluator")

EVALUATE_SQL = """
INSERT INTO prediction_evaluations (
    prediction_id, symbol, bar_ts, target_ts, model_version,
    prob_up, predicted_label, entry_close, target_close,
    actual_return_5m, actual_label, is_correct, brier_score, total_e2e_ms
)
SELECT
    p.id,
    p.symbol,
    p.bar_ts,
    b_fut.bar_ts AS target_ts,
    p.model_version,
    p.prob_up,
    p.signal AS predicted_label,
    b_ent.close AS entry_close,
    b_fut.close AS target_close,
    (b_fut.close - b_ent.close) / NULLIF(b_ent.close, 0) AS actual_return_5m,
    CASE WHEN b_fut.close > b_ent.close THEN 1 ELSE 0 END AS actual_label,
    CASE
        WHEN p.signal = (CASE WHEN b_fut.close > b_ent.close THEN 1 ELSE 0 END)
        THEN 1 ELSE 0
    END AS is_correct,
    POWER(p.prob_up - (CASE WHEN b_fut.close > b_ent.close THEN 1.0 ELSE 0.0 END), 2) AS brier_score,
    p.total_e2e_ms
FROM predictions p
JOIN bars_1m b_ent
    ON b_ent.symbol = p.symbol AND b_ent.bar_ts = p.bar_ts
JOIN bars_1m b_fut
    ON b_fut.symbol = p.symbol AND b_fut.bar_ts = p.bar_ts + INTERVAL '5 minutes'
LEFT JOIN prediction_evaluations e
    ON e.prediction_id = p.id
WHERE e.id IS NULL
  AND (%s::text IS NULL OR p.symbol = %s)
  AND (%s::timestamptz IS NULL OR b_fut.bar_ts = %s)
ON CONFLICT (prediction_id) DO NOTHING
"""


def evaluate_matured(conn, symbol: str | None = None, target_ts: str | None = None) -> int:
    """Score matured predictions whose t + 5m close bar is available."""
    cur = conn.execute(EVALUATE_SQL, (symbol, symbol, target_ts, target_ts))
    count = cur.rowcount or 0
    if count > 0:
        if symbol and target_ts:
            log.info("Evaluated %d matured 5m prediction(s) for %s @ %s", count, symbol, target_ts)
        else:
            log.info("Backfilled %d matured 5m ground-truth evaluation(s)", count)
    return count
