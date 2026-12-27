"""Live 5-minute ground-truth evaluation metrics, confusion matrix, and rolling series."""

from collections import deque
from datetime import UTC, datetime

from db import parse_window, query

from .drift import get_prediction_drift


def get_evaluation(window: str = "24h") -> dict:
    interval = parse_window(window)
    agg = query(
        """
        SELECT
            COUNT(*) AS n,
            COALESCE(SUM(CASE WHEN predicted_label = 1 AND actual_label = 1 THEN 1 ELSE 0 END), 0) AS tp,
            COALESCE(SUM(CASE WHEN predicted_label = 1 AND actual_label = 0 THEN 1 ELSE 0 END), 0) AS fp,
            COALESCE(SUM(CASE WHEN predicted_label = 0 AND actual_label = 1 THEN 1 ELSE 0 END), 0) AS fn,
            COALESCE(SUM(CASE WHEN predicted_label = 0 AND actual_label = 0 THEN 1 ELSE 0 END), 0) AS tn,
            COALESCE(AVG(brier_score), 0.0) AS brier_score,
            COALESCE(AVG(total_e2e_ms), 0.0) AS avg_e2e_ms,
            MAX(target_ts) AS last_evaluated_at
        FROM prediction_evaluations
        WHERE target_ts >= NOW() - %s::interval
        """,
        (interval,),
    )[0]

    n = int(agg["n"])
    tp, fp, fn, tn = int(agg["tp"]), int(agg["fp"]), int(agg["fn"]), int(agg["tn"])
    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    brier = float(agg["brier_score"]) if n else 0.0
    actual_up_rate = (tp + fn) / n if n else 0.0
    pred_up_rate = (tp + fp) / n if n else 0.0
    climatology = actual_up_rate * (1.0 - actual_up_rate)
    brier_skill = (1.0 - brier / climatology) if (n and climatology > 0) else 0.0

    # 5-minute horizon rolling accuracy vs latency loop
    eval_rows = query(
        """
        SELECT target_ts, is_correct, brier_score, total_e2e_ms
        FROM prediction_evaluations
        WHERE target_ts >= NOW() - %s::interval
        ORDER BY target_ts ASC, id ASC
        """,
        (interval,),
    )
    buckets: dict[int, list[dict]] = {}
    for r in eval_rows:
        epoch = int(r["target_ts"].timestamp())
        bkey = (epoch // 300) * 300
        buckets.setdefault(bkey, []).append(r)

    trail_corr: deque[int] = deque(maxlen=60)
    trail_brier: deque[float] = deque(maxlen=60)
    series = []
    for bkey in sorted(buckets):
        rows_b = buckets[bkey]
        for r in rows_b:
            trail_corr.append(int(r["is_correct"]))
            trail_brier.append(float(r["brier_score"]))
        bn = len(rows_b)
        b_acc = sum(int(r["is_correct"]) for r in rows_b) / bn
        b_lat = sum(float(r["total_e2e_ms"]) for r in rows_b) / bn
        r_acc = sum(trail_corr) / len(trail_corr)
        r_brier = sum(trail_brier) / len(trail_brier)
        series.append({
            "t": datetime.fromtimestamp(bkey, tz=UTC).isoformat(),
            "n": bn,
            "bucket_accuracy_pct": round(b_acc * 100.0, 2),
            "rolling_accuracy_pct": round(r_acc * 100.0, 2),
            "rolling_brier": round(r_brier, 4),
            "avg_e2e_ms": round(b_lat, 3),
        })

    if len(series) > 96:
        series = series[-96:]

    recent_labels_rows = query(
        """
        SELECT symbol, bar_ts, target_ts, entry_close, target_close,
               actual_return_5m, prob_up, predicted_label, actual_label,
               is_correct, brier_score, total_e2e_ms
        FROM prediction_evaluations
        ORDER BY target_ts DESC, id DESC
        LIMIT 6
        """
    )
    recent_labels = [
        {
            "symbol": r["symbol"],
            "bar_ts": r["bar_ts"].isoformat(),
            "target_ts": r["target_ts"].isoformat(),
            "entry_close": round(float(r["entry_close"]), 2),
            "target_close": round(float(r["target_close"]), 2),
            "actual_return_5m_pct": round(float(r["actual_return_5m"]) * 100.0, 4),
            "prob_up": round(float(r["prob_up"]), 4),
            "predicted_label": int(r["predicted_label"]),
            "actual_label": int(r["actual_label"]),
            "is_correct": bool(r["is_correct"]),
            "brier_score": round(float(r["brier_score"]), 4),
            "total_e2e_ms": round(float(r["total_e2e_ms"]), 2),
        }
        for r in recent_labels_rows
    ]

    return {
        "window": window,
        "horizon_minutes": 5,
        "samples": n,
        "last_evaluated_at": agg["last_evaluated_at"].isoformat() if agg["last_evaluated_at"] else None,
        "metrics": {
            "accuracy_pct": round(accuracy * 100.0, 2),
            "precision_pct": round(precision * 100.0, 2),
            "recall_pct": round(recall * 100.0, 2),
            "f1_pct": round(f1 * 100.0, 2),
            "brier_score": round(brier, 4),
            "brier_skill": round(brier_skill, 4),
            "avg_e2e_ms": round(float(agg["avg_e2e_ms"]), 3),
            "actual_up_rate_pct": round(actual_up_rate * 100.0, 2),
            "pred_up_rate_pct": round(pred_up_rate * 100.0, 2),
        },
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "prediction_drift": get_prediction_drift(),
        "series": series,
        "recent_labels": recent_labels,
    }
