"""Mock broker shadow strategy summaries, equity curves, and recent trades queries."""

from db import query

STRATEGIES = ("lgbm_champion", "ema_baseline", "buy_and_hold")


def get_strategies_summary() -> dict:
    t_rows = query(
        "SELECT strategy, COUNT(*) AS trades, COUNT(*) FILTER (WHERE side='SELL') AS sells, "
        "COUNT(*) FILTER (WHERE side='SELL' AND realized_pnl > 0) AS wins FROM trades GROUP BY strategy"
    )
    t_map = {r["strategy"]: r for r in t_rows}
    out = {}
    for strat in STRATEGIES:
        snaps = list(reversed(query(
            "SELECT bar_ts, equity, cash, realized_pnl, unrealized_pnl FROM equity_snapshots "
            "WHERE strategy = %s ORDER BY bar_ts DESC, id DESC LIMIT 240",
            (strat,),
        )))
        peak, max_dd = 10_000.0, 0.0
        for s in snaps:
            peak = max(peak, float(s["equity"]))
            max_dd = max(max_dd, (peak - float(s["equity"])) / peak if peak > 0 else 0.0)
        last = snaps[-1] if snaps else {"equity": 10_000.0, "cash": 10_000.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0}
        ts = t_map.get(strat, {"trades": 0, "sells": 0, "wins": 0})
        out[strat] = {
            "equity": round(float(last["equity"]), 2),
            "return_pct": round((float(last["equity"]) / 10_000.0 - 1.0) * 100.0, 3),
            "cash": round(float(last["cash"]), 2),
            "realized_pnl": round(float(last["realized_pnl"]), 2),
            "unrealized_pnl": round(float(last["unrealized_pnl"]), 2),
            "max_drawdown_pct": round(max_dd * 100.0, 3),
            "trades": int(ts["trades"]),
            "win_rate_pct": round(ts["wins"] / ts["sells"] * 100.0, 2) if ts["sells"] else 0.0,
            "curve": [{"t": s["bar_ts"].isoformat(), "y": round(float(s["equity"]), 2)} for s in snaps],
        }
    return {"strategies": out}


def get_trades(limit: int) -> dict:
    rows = query(
        "SELECT id, strategy, symbol, side, price, qty, fee, realized_pnl, bar_ts "
        "FROM trades ORDER BY bar_ts DESC, id DESC LIMIT %s",
        (limit,),
    )
    return {"trades": [{**r, "bar_ts": r["bar_ts"].isoformat()} for r in rows]}
