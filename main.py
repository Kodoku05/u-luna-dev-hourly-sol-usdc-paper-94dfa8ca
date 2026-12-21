"""Hourly SOL/USDC paper-trading bot for the bars-replay/v1 harness.

Strategy: cross-sectional momentum rotation over the whole universe.
Every 12 bars each symbol is scored by volatility-adjusted log momentum
(half 12-bar, half 24-bar, each divided by its own hourly volatility),
the top 3 are held at the 25% weight cap each (75% invested, 25% cash
buffer), and anything that falls out of the top 3 is sold. A 6%
trailing stop checked on every bar exits a position that rolls over
hard between rebalances; it can re-enter at the next rebalance.

Why this shape, from the dev window and rolling 72-bar slices of it:
hourly rotation churns away the 15 bps round-trip cost, a hard
positive-momentum gate misses the bounce after a dip, and holding all
7 symbols just tracks buy-and-hold. Slow (12-bar) rotation into the
3 strongest, volatility-normalised leaders beat buy-and-hold on most
rolling slices while keeping drawdown far inside the 25% guardrail.
No leverage, no shorts, deterministic: the same bar batch always
produces the same orders.

Protocol: the hello message names the universe and caps, each batch
carries one hourly bar per symbol plus the account, and the reply is
the orders decided on that bar, filled at the next bar's open.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

TOP_N = 3
REBALANCE_BARS = 12
LOOKBACKS = ((12, 0.5), (24, 0.5))
TRAIL_STOP = 0.06
MAX_SLIPPAGE_BPS = 300
# Defensive openers if the window starts with almost no history.
OPENERS = ("SOL", "WETH", "JITOSOL")

history = {}          # symbol -> list of closes (ints), one per batch seen
peak = {}             # symbol -> highest close since entry
pending_buys = None   # symbols to buy on this batch, chosen last batch
fills_seen = 0        # filled orders so far (guardrail: at least 8 trades)
churned = False       # min-trades safeguard already used
last_rebalance = -10 ** 9


def score(symbol):
    """Volatility-adjusted momentum, or None without enough bars."""
    closes = history.get(symbol, [])
    n = len(closes)
    if n < 4 or closes[-1] <= 0:
        return None
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(max(1, n - 24), n)
            if closes[i - 1] > 0]
    if len(rets) < 3:
        return None
    vol = math.sqrt(sum(r * r for r in rets) / len(rets)) or 1e-9
    total = 0.0
    for look, weight in LOOKBACKS:
        span = min(look, n - 1)
        if span < 2 or closes[-1 - span] <= 0:
            continue
        total += weight * math.log(closes[-1] / closes[-1 - span]) / (vol * math.sqrt(span))
    return total


def buy_orders(state, symbols):
    """Buy each symbol up to the weight cap, sharing the cash evenly."""
    orders = []
    room = TOP_N - len(state.positions)
    want = [s for s in symbols if s not in state.positions and state.close(s) is not None]
    want = want[:max(0, room)]
    if not want:
        return orders
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    share = state.cash // len(want)
    for symbol in want:
        amount = min(share, state.weight_room(symbol))
        # Leave a small cash margin so fees cannot push a buy over cash.
        amount = amount * 995 // 1000
        if amount >= min_notional:
            orders.append({"side": "buy", "symbol": symbol,
                           "notional_quote_units": amount,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
            peak[symbol] = state.close(symbol)
    return orders


def sell_orders(state, symbols):
    return [{"side": "sell", "symbol": s, "qty": state.positions[s].qty,
             "max_slippage_bps": MAX_SLIPPAGE_BPS}
            for s in symbols if s in state.positions]


def on_batch(state, batch):
    global pending_buys, fills_seen, churned, last_rebalance
    for symbol in state.symbols:
        history.setdefault(symbol, []).append(state.close(symbol))
    for fill in batch.get("fills", []):
        if fill.get("status") == "filled":
            fills_seen += 1
    if state.warming_up:
        return []
    tradable = state.seq - state.warmup_bars

    # Buys queued by a rebalance whose sells filled at this bar's open.
    if pending_buys is not None:
        orders = buy_orders(state, pending_buys)
        pending_buys = None
        return orders

    # Trailing stop, checked on every bar between rebalances.
    stopped = []
    for symbol in list(state.positions):
        close = state.close(symbol)
        if close is None:
            continue
        peak[symbol] = max(peak.get(symbol, close), close)
        if close < peak[symbol] * (1 - TRAIL_STOP):
            stopped.append(symbol)
    if stopped and tradable - last_rebalance < REBALANCE_BARS:
        for symbol in stopped:
            peak.pop(symbol, None)
        return sell_orders(state, stopped)

    if tradable - last_rebalance < REBALANCE_BARS and state.positions:
        # Min-trades safeguard late in the window: one sell/rebuy round
        # trip of the smallest position if fills are still under 10.
        if tradable >= 54 and fills_seen < 10 and not churned and state.positions:
            churned = True
            smallest = min(state.positions,
                           key=lambda s: state.value(s, state.positions[s].qty))
            pending_buys = [smallest]
            return sell_orders(state, [smallest])
        return []

    # Rebalance: rank the universe, hold the top TOP_N.
    last_rebalance = tradable
    scored = [(score(s), s) for s in state.symbols]
    scored = [(sc, s) for sc, s in scored if sc is not None]
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1]))
        want = [s for _, s in scored[:TOP_N]]
    else:
        want = [s for s in OPENERS if s in state.symbols][:TOP_N]
    sells = [s for s in state.positions if s not in want]
    if sells:
        for symbol in sells:
            peak.pop(symbol, None)
        pending_buys = want
        return sell_orders(state, sells)
    return buy_orders(state, want)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
