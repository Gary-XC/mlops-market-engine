"""Input feature z-score drift and prediction distribution drift (PSI) queries."""

import math

from db import load_meta, parse_window, query

FEATURES = ("return_1m", "rel_range", "gap")
PROB_BINS = (
    ("<0.48", float("-inf"), 0.48),
    ("0.48-0.49", 0.48, 0.49),
    ("0.49-0.50", 0.49, 0.50),
    ("0.50-0.51", 0.50, 0.51),
    ("0.51-0.52", 0.51, 0.52),
    (">=0.52", 0.52, float("inf")),
)


def get_drift(window: str) -> dict:
    aggs = ", ".join(
        f"AVG({f}) AS m_{f}, AVG(ABS(z_{f})) AS az_{f}, MAX(ABS(z_{f})) AS mz_{f}" for f in FEATURES
    )
    row = query(
        f"SELECT COUNT(*) AS n, {aggs} FROM predictions WHERE created_at >= NOW() - %s::interval",
        (parse_window(window),),
    )[0]
    stats = load_meta().get("feature_stats", {})
    features = {}
    for f in FEATURES:
        az = float(row[f"az_{f}"] or 0.0)
        features[f] = {
            "live_mean": float(row[f"m_{f}"] or 0.0),
            "train_mean": float(stats.get(f, {}).get("mean", 0.0)),
            "train_std": float(stats.get(f, {}).get("std", 0.0)),
            "mean_abs_z": round(az, 3),
            "max_abs_z": round(float(row[f"mz_{f}"] or 0.0), 3),
            "status": "drift" if az >= 3.0 else ("warning" if az >= 2.0 else "normal"),
        }
    return {"window": window, "samples": int(row["n"]), "features": features}


def get_prediction_drift() -> dict:
    """Compare recent 1h prob_up distribution vs historical baseline (up to 7d) using PSI."""
    recent_rows = query(
        "SELECT prob_up, signal FROM predictions WHERE created_at >= NOW() - INTERVAL '1 hour' ORDER BY created_at ASC"
    )
    base_rows = query(
        "SELECT prob_up, signal FROM predictions "
        "WHERE created_at < NOW() - INTERVAL '1 hour' AND created_at >= NOW() - INTERVAL '7 days' "
        "ORDER BY created_at ASC"
    )
    if len(base_rows) < 20:
        all_rows = query("SELECT prob_up, signal FROM predictions ORDER BY created_at ASC")
        mid = len(all_rows) // 2
        base_rows, recent_rows = all_rows[:mid], all_rows[mid:]

    def _stats(rows: list[dict]) -> tuple[float, float, float]:
        if not rows:
            return 0.5, 0.0, 0.0
        vals = [float(r["prob_up"]) for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        pos_rate = sum(int(r["signal"]) for r in rows) / len(rows)
        return mean, math.sqrt(var), pos_rate

    rec_mean, rec_std, rec_pos = _stats(recent_rows)
    base_mean, base_std, base_pos = _stats(base_rows)

    rec_n, base_n = len(recent_rows), len(base_rows)
    eps = 1e-4
    psi = 0.0
    bins_out = []
    for label, lo, hi in PROB_BINS:
        rn = sum(1 for r in recent_rows if lo <= float(r["prob_up"]) < hi)
        bn = sum(1 for r in base_rows if lo <= float(r["prob_up"]) < hi)
        rp = rn / rec_n if rec_n else 0.0
        bp = bn / base_n if base_n else 0.0
        if rec_n >= 10 and base_n >= 10:
            p_r, p_b = max(rp, eps), max(bp, eps)
            psi += (p_r - p_b) * math.log(p_r / p_b)
        bins_out.append({
            "label": label,
            "recent_pct": round(rp * 100.0, 2),
            "baseline_pct": round(bp * 100.0, 2),
            "recent_n": rn,
            "baseline_n": bn,
        })

    status = "drift" if psi >= 0.25 else ("warning" if psi >= 0.10 else "normal")
    return {
        "psi": round(psi, 4),
        "status": status,
        "recent_samples": rec_n,
        "baseline_samples": base_n,
        "recent_mean": round(rec_mean, 4),
        "baseline_mean": round(base_mean, 4),
        "mean_shift": round(rec_mean - base_mean, 4),
        "recent_std": round(rec_std, 4),
        "baseline_std": round(base_std, 4),
        "recent_pos_rate_pct": round(rec_pos * 100.0, 2),
        "baseline_pos_rate_pct": round(base_pos * 100.0, 2),
        "bins": bins_out,
    }
