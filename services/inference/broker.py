"""Mock broker (0.1% fee/slippage) and online EMA(12/26) baseline tracker."""


class EmaTracker:
    def __init__(self, fast: int = 12, slow: int = 26):
        self.af, self.as_ = 2.0 / (fast + 1), 2.0 / (slow + 1)
        self.state: dict[str, tuple[float, float]] = {}

    def update(self, symbol: str, close: float) -> int:
        if symbol not in self.state:
            self.state[symbol] = (close, close)
            return 0
        ef, es = self.state[symbol]
        ef = self.af * close + (1.0 - self.af) * ef
        es = self.as_ * close + (1.0 - self.as_) * es
        self.state[symbol] = (ef, es)
        return 1 if ef > es else 0


class MockBroker:
    def __init__(self, strategy: str, initial_cash: float = 10_000.0, fee_rate: float = 0.001, slots: int = 2):
        self.strategy, self.fee_rate, self.slot_budget = strategy, fee_rate, initial_cash / slots
        self.cash, self.realized_pnl = initial_cash, 0.0
        self.positions: dict[str, dict[str, float]] = {}
        self.last_price: dict[str, float] = {}

    def on_signal(self, symbol: str, price: float, signal: int, bar_ts: str) -> dict | None:
        self.last_price[symbol] = price
        pos = self.positions.get(symbol)

        if signal == 1 and not pos:
            budget = min(self.cash, self.slot_budget)
            if budget <= 0:
                return None
            fee = budget * self.fee_rate
            qty = (budget - fee) / price
            self.cash -= budget
            self.realized_pnl -= fee
            self.positions[symbol] = {"qty": qty, "avg_entry": price, "entry_fee": fee}
            return {"strategy": self.strategy, "symbol": symbol, "side": "BUY", "price": price, "qty": qty, "fee": fee, "realized_pnl": 0.0, "bar_ts": bar_ts}

        if signal == 0 and pos:
            qty, gross = pos["qty"], pos["qty"] * price
            fee = gross * self.fee_rate
            sell_pnl = (price - pos["avg_entry"]) * qty - fee
            self.cash += gross - fee
            self.realized_pnl += sell_pnl
            del self.positions[symbol]
            return {"strategy": self.strategy, "symbol": symbol, "side": "SELL", "price": price, "qty": qty, "fee": fee, "realized_pnl": sell_pnl - pos["entry_fee"], "bar_ts": bar_ts}
        return None

    def snapshot(self, bar_ts: str) -> dict:
        unrealized = sum((self.last_price[s] - p["avg_entry"]) * p["qty"] for s, p in self.positions.items())
        pos_val = sum(self.last_price[s] * p["qty"] for s, p in self.positions.items())
        return {"strategy": self.strategy, "bar_ts": bar_ts, "equity": self.cash + pos_val, "cash": self.cash, "realized_pnl": self.realized_pnl, "unrealized_pnl": unrealized}
