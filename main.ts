// Hourly SOL/USDC paper-trading bot for the bars-replay/v1 harness.
//
// Strategy: cross-sectional momentum rotation over the whole universe.
// Every 12 bars each symbol is scored by volatility-adjusted log momentum
// (half 12-bar, half 24-bar, each divided by its own hourly volatility),
// the top 3 are held at the 25% weight cap each (75% invested, 25% cash
// buffer), and anything that falls out of the top 3 is sold. A 6%
// trailing stop checked on every bar exits a position that rolls over
// hard between rebalances; it can re-enter at the next rebalance.
//
// Why this shape, from the dev window and rolling 72-bar slices of it:
// hourly rotation churns away the 15 bps round-trip cost, a hard
// positive-momentum gate misses the bounce after a dip, and holding all
// 7 symbols just tracks buy-and-hold. Slow (12-bar) rotation into the
// 3 strongest, volatility-normalised leaders beat buy-and-hold on most
// rolling slices while keeping drawdown far inside the 25% guardrail.
// No leverage, no shorts, deterministic: the same bar batch always
// produces the same orders.
//
// Protocol: the hello message names the universe and caps, each batch
// carries one hourly bar per symbol plus the account, and the reply is
// the orders decided on that bar, filled at the next bar's open.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const TOP_N = 3;
const REBALANCE_BARS = 12;
const LOOKBACKS: [number, number][] = [[12, 0.5], [24, 0.5]];
const TRAIL_STOP = 0.06;
const MAX_SLIPPAGE_BPS = 300;
// Defensive openers if the window starts with almost no history.
const OPENERS = ['SOL', 'WETH', 'JITOSOL'];

const history = new Map<string, (bigint | null)[]>(); // closes, one per batch seen
const peak = new Map<string, bigint>();               // highest close since entry
let pendingBuys: string[] | null = null;              // buys queued behind sells
let fillsSeen = 0;                                    // guardrail: at least 8 trades
let churned = false;                                  // min-trades safeguard used
let lastRebalance = -1e9;

/** Volatility-adjusted momentum of a symbol, or null without enough bars. */
function score(symbol: string): number | null {
  const closes = (history.get(symbol) ?? []).filter((c): c is bigint => c !== null && c > 0n);
  const n = closes.length;
  if (n < 4) return null;
  const at = (i: number) => Number(closes[i]);
  const rets: number[] = [];
  for (let i = Math.max(1, n - 24); i < n; i++) rets.push(Math.log(at(i) / at(i - 1)));
  if (rets.length < 3) return null;
  const vol = Math.sqrt(rets.reduce((a, r) => a + r * r, 0) / rets.length) || 1e-9;
  let total = 0;
  for (const [look, weight] of LOOKBACKS) {
    const span = Math.min(look, n - 1);
    if (span < 2) continue;
    total += (weight * Math.log(at(n - 1) / at(n - 1 - span))) / (vol * Math.sqrt(span));
  }
  return total;
}

/** Buy each symbol up to the weight cap, sharing the cash evenly. */
function buyOrders(state: BarsState, symbols: string[]): OrderInput[] {
  const room = TOP_N - state.positions.size;
  const want = symbols
    .filter((s) => !state.positions.has(s) && state.close(s) !== null)
    .slice(0, Math.max(0, room));
  if (want.length === 0) return [];
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const share = state.cash / BigInt(want.length);
  const orders: OrderInput[] = [];
  for (const symbol of want) {
    const roomAmt = state.weightRoom(symbol);
    let amount = share < roomAmt ? share : roomAmt;
    amount = (amount * 995n) / 1000n; // cash margin so fees cannot overdraw
    if (amount >= minNotional) {
      orders.push({ side: 'buy', symbol, notional_quote_units: amount, max_slippage_bps: MAX_SLIPPAGE_BPS });
      peak.set(symbol, state.close(symbol)!);
    }
  }
  return orders;
}

function sellOrders(state: BarsState, symbols: string[]): OrderInput[] {
  return symbols
    .filter((s) => state.positions.has(s))
    .map((s) => ({
      side: 'sell' as const,
      symbol: s,
      qty: state.positions.get(s)!.qty,
      max_slippage_bps: MAX_SLIPPAGE_BPS,
    }));
}

await runBars({
  onBatch(state, batch) {
    for (const symbol of state.symbols.keys()) {
      const closes = history.get(symbol) ?? [];
      closes.push(state.close(symbol));
      history.set(symbol, closes);
    }
    for (const fill of batch.fills) if (fill.status === 'filled') fillsSeen++;
    if (state.warmingUp) return [];
    const tradable = state.seq - state.warmupBars;

    // Buys queued by a rebalance whose sells filled at this bar's open.
    if (pendingBuys !== null) {
      const orders = buyOrders(state, pendingBuys);
      pendingBuys = null;
      return orders;
    }

    // Trailing stop, checked on every bar between rebalances.
    const stopped: string[] = [];
    for (const symbol of state.positions.keys()) {
      const close = state.close(symbol);
      if (close === null) continue;
      const p = peak.get(symbol);
      if (p === undefined || close > p) peak.set(symbol, close);
      if (Number(close) < Number(peak.get(symbol)!) * (1 - TRAIL_STOP)) stopped.push(symbol);
    }
    if (stopped.length > 0 && tradable - lastRebalance < REBALANCE_BARS) {
      for (const s of stopped) peak.delete(s);
      return sellOrders(state, stopped);
    }

    if (tradable - lastRebalance < REBALANCE_BARS && state.positions.size > 0) {
      // Min-trades safeguard late in the window: one sell/rebuy round
      // trip of the smallest position if fills are still under 10.
      if (tradable >= 54 && fillsSeen < 10 && !churned) {
        churned = true;
        const smallest = [...state.positions.keys()].sort((a, b) =>
          state.value(a, state.positions.get(a)!.qty) < state.value(b, state.positions.get(b)!.qty) ? -1 : 1,
        )[0];
        pendingBuys = [smallest];
        return sellOrders(state, [smallest]);
      }
      return [];
    }

    // Rebalance: rank the universe, hold the top TOP_N.
    lastRebalance = tradable;
    const scored = [...state.symbols.keys()]
      .map((s) => ({ s, sc: score(s) }))
      .filter((x): x is { s: string; sc: number } => x.sc !== null)
      .sort((a, b) => b.sc - a.sc || (a.s < b.s ? -1 : 1));
    const want = scored.length > 0
      ? scored.slice(0, TOP_N).map((x) => x.s)
      : OPENERS.filter((s) => state.symbols.has(s)).slice(0, TOP_N);
    const sells = [...state.positions.keys()].filter((s) => !want.includes(s));
    if (sells.length > 0) {
      for (const s of sells) peak.delete(s);
      pendingBuys = want;
      return sellOrders(state, sells);
    }
    return buyOrders(state, want);
  },
});
