"""Hourly cross-sectional momentum bot for agent-fun/bars-replay/v1.

Long-only paper trading over hourly bars. The idea is simple and robust:
start diversified so the first hours are not missed, then keep rotating
toward the symbols whose recent multi-horizon trend is strongest relative
to their own volatility, while scaling total exposure down when the whole
universe is falling. A deadband and a per-rebalance trade cap keep fee,
slippage and pool-impact drag low. Deterministic, standard library only,
no clock, no network, no randomness: the same bars always produce the
same orders.
"""

import json
import math
import sys

# --- strategy constants (round numbers, chosen for robustness) ---
MAX_WEIGHT = 0.24          # per-symbol cap, safely under the 25% harness cap
REBALANCE_EVERY = 6        # bars between rebalances: hourly momentum is
                           # noisy, and every rotation pays fee + slippage
                           # + pool impact, so checks are quarter-daily
DEADBAND = 0.05            # ignore target drifts under 5% of equity
MAX_TRADE = 0.04           # largest adjustment order, share of equity:
                           # partial adjustment toward the target, which
                           # smooths whipsaws instead of chasing them
FIRST_TRADE = 0.11         # first deployment is larger (roughly an
                           # equal slice of every symbol), so a rising
                           # window is not missed while easing in
CASH_BUFFER = 0.04         # cash kept back so buys never wait on sells
SLIPPAGE_BPS = 250         # bound on next-open move plus impact
HORIZONS = ((3, 0.20), (6, 0.30), (12, 0.30), (24, 0.20))
TOP_N = 4                  # most symbols held at target weight


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class SymbolState:
    """Close-price history and running statistics for one symbol."""

    __slots__ = ("closes", "peak_since_entry", "held")

    def __init__(self):
        self.closes = []
        self.peak_since_entry = None
        self.held = False

    def add(self, close):
        if close and close > 0:
            self.closes.append(float(close))
            if len(self.closes) > 96:
                self.closes.pop(0)
            if self.held:
                if self.peak_since_entry is None or close > self.peak_since_entry:
                    self.peak_since_entry = float(close)

    def ret(self, hours):
        """Log return over the last `hours` bars, or None if too short."""
        if len(self.closes) <= hours:
            return None
        old = self.closes[-1 - hours]
        if old <= 0:
            return None
        return math.log(self.closes[-1] / old)

    def vol(self):
        """Hourly log-return volatility over the recent window."""
        c = self.closes[-25:]
        if len(c) < 4:
            return 0.008
        rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i - 1] > 0]
        if len(rets) < 3:
            return 0.008
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return clamp(math.sqrt(var), 0.002, 0.04)

    def ema_gap(self):
        """Fast EMA minus slow EMA, as a fraction of price."""
        if len(self.closes) < 8:
            return 0.0
        fast = slow = self.closes[0]
        for price in self.closes[1:]:
            fast += (2.0 / 7.0) * (price - fast)
            slow += (2.0 / 19.0) * (price - slow)
        if slow <= 0:
            return 0.0
        return (fast - slow) / slow

    def score(self):
        """Volatility-normalised multi-horizon momentum score.

        Each horizon's return is divided by the move expected from noise
        alone (vol * sqrt(hours)), so a steady grind and a wild spike of
        the same size do not count equally. Horizons without enough
        history are skipped and the rest re-weighted, which lets the bot
        act from the first few bars of a short forward window.
        """
        vol = self.vol()
        total = 0.0
        weight = 0.0
        for hours, w in HORIZONS:
            r = self.ret(hours)
            if r is None:
                continue
            total += w * r / (vol * math.sqrt(hours))
            weight += w
        if weight == 0:
            return 0.0
        trend = self.ema_gap() / (vol * 3.0)
        return total / weight + 0.35 * clamp(trend, -2.0, 2.0)


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.state = {s: SymbolState() for s in self.symbols}
        self.seq = -1
        self.started = False
        self.order_no = 0
        self.pending_buys = set()  # symbols to top up next bar with sell
                                   # proceeds (a reply's sells never fund
                                   # its own buys)

    # -- account helpers -------------------------------------------------
    def position_value(self, symbol, qty, price):
        meta = self.meta[symbol]
        return qty * price * 10 ** self.quote_scale // 10 ** (
            int(meta["qty_scale"]) + int(meta["price_scale"])
        )

    def qty_for_value(self, symbol, value, price):
        meta = self.meta[symbol]
        return value * 10 ** (int(meta["qty_scale"]) + int(meta["price_scale"])) // (
            price * 10 ** self.quote_scale
        )

    # -- target weights ----------------------------------------------------
    def targets(self):
        """Desired weight per symbol (share of equity), long-only."""
        scores = {s: self.state[s].score() for s in self.symbols}
        ranked = sorted(self.symbols, key=lambda s: scores[s], reverse=True)

        # Market regime: how broad and how strong is the recent move?
        moves = []
        for s in self.symbols:
            r = self.state[s].ret(6)
            if r is None:
                r = self.state[s].ret(3)
            if r is not None:
                moves.append(r)
        breadth = 0.5
        median_move = 0.0
        if moves:
            ordered = sorted(moves)
            median_move = ordered[len(ordered) // 2]
            breadth = sum(1 for m in moves if m > 0) / len(moves)

        # Gross exposure: full when the universe rises together, scaled
        # back toward cash in a broad decline, never fully out (a sharp
        # reversal should not find the bot flat and chasing).
        gross = 0.55 + 0.45 * breadth
        if median_move < -0.01:
            gross -= 0.20
        elif median_move > 0.01:
            gross += 0.05
        gross = clamp(gross, 0.30, 1.0 - CASH_BUFFER)

        # First tradable bars have almost no history: hold everything
        # roughly equally (like buy-and-hold) and let momentum take over
        # as bars accumulate, instead of sitting in cash.
        history = max((len(self.state[s].closes) for s in self.symbols), default=0)
        if history < 4:
            each = min(MAX_WEIGHT, gross / max(1, len(self.symbols)))
            return {s: each for s in self.symbols}

        positive = [s for s in ranked if scores[s] > 0.05]
        chosen = positive[:TOP_N]
        if not chosen:
            # Nothing trending up: keep a small stake in the two least
            # weak names so a reversal is participated in, rest cash.
            chosen = ranked[:2]
            gross = min(gross, 0.30)

        # Weight by score strength, damped by volatility, capped.
        raw = {}
        for s in chosen:
            strength = max(scores[s], 0.05) ** 0.7
            raw[s] = strength / (0.004 + self.state[s].vol())
        total = sum(raw.values())
        weights = {}
        for s in self.symbols:
            weights[s] = 0.0
        leftover = gross
        for s in chosen:
            w = min(MAX_WEIGHT, gross * raw[s] / total)
            weights[s] = w
            leftover -= w
        # Redistribute what the cap clipped, to names still under it.
        for _ in range(3):
            room = [s for s in chosen if weights[s] < MAX_WEIGHT - 1e-9]
            if leftover <= 1e-9 or not room:
                break
            share = leftover / len(room)
            for s in room:
                add = min(share, MAX_WEIGHT - weights[s])
                weights[s] += add
                leftover -= add

        # Trailing protection: a held name well off its peak with fading
        # momentum is cut hard rather than ridden down.
        for s in self.symbols:
            st = self.state[s]
            if st.held and st.peak_since_entry and st.closes:
                drawdown = st.closes[-1] / st.peak_since_entry - 1.0
                if drawdown < -0.04 and scores[s] < 0:
                    weights[s] = min(weights[s], 0.03)
        return weights

    # -- one batch ---------------------------------------------------------
    def on_batch(self, batch):
        self.seq = int(batch["seq"])
        bars = {b["symbol"]: b for b in batch.get("bars", [])}
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        held = {}
        for pos in account.get("positions", []):
            held[pos["symbol"]] = int(pos["qty"])

        for symbol, bar in bars.items():
            if symbol in self.state:
                self.state[symbol].held = held.get(symbol, 0) > 0
                if not self.state[symbol].held:
                    self.state[symbol].peak_since_entry = None
                self.state[symbol].add(int(bar["c"]))

        if self.seq < self.warmup or equity <= 0:
            return []

        due = (not self.started) or (self.seq - self.warmup) % REBALANCE_EVERY == 0
        buy_only = bool(self.pending_buys) and not due
        planned = self.pending_buys
        if not due and not buy_only:
            return []
        first = not self.started
        self.started = True
        self.pending_buys = set()
        step = FIRST_TRADE if first else MAX_TRADE

        weights = self.targets()
        sells = []
        buys = []
        for symbol in self.symbols:
            bar = bars.get(symbol)
            if bar is None:
                continue
            price = int(bar["c"])
            if price <= 0:
                continue
            current = self.position_value(symbol, held.get(symbol, 0), price) / equity
            drift = weights[symbol] - current
            if abs(drift) < DEADBAND and not (weights[symbol] == 0.0 and current > 0.01):
                continue
            trade = clamp(drift, -step, step)
            if weights[symbol] == 0.0 and (
                current <= step or self.state[symbol].score() < -0.5
            ):
                trade = -current  # full exit of a dropped, falling name
            value = int(abs(trade) * equity)
            if value < 1_000_000:  # harness minimum notional: 1 USDC
                continue
            if trade < 0 and held.get(symbol, 0) > 0 and not buy_only:
                qty = min(held[symbol], self.qty_for_value(symbol, value, price))
                if qty > 0:
                    sells.append((symbol, qty))
            elif trade > 0 and (not buy_only or symbol in planned):
                buys.append((symbol, value))

        if sells and buys:
            self.pending_buys = {symbol for symbol, _ in buys}
        orders = []
        for symbol, qty in sells:
            orders.append(self._order("sell", symbol, qty))
        # Buys are funded by cash on hand only; sell proceeds land later.
        spendable = max(0, cash - int(CASH_BUFFER * equity))
        for symbol, value in buys:
            value = min(value, spendable)
            if value < 1_000_000:
                continue
            spendable -= value
            orders.append(self._order("buy", symbol, value))
        return orders[: self.max_orders]

    def _order(self, side, symbol, amount):
        self.order_no += 1
        order = {
            "side": side,
            "client_id": "o%d" % self.order_no,
            "symbol": symbol,
            "max_slippage_bps": SLIPPAGE_BPS,
        }
        if side == "buy":
            order["notional_quote_units"] = str(int(amount))
        else:
            order["qty"] = str(int(amount))
        return order


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            orders = bot.on_batch(msg)
            reply = {"type": "reply", "seq": int(msg["seq"]), "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
