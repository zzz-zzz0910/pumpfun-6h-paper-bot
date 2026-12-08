"""Pump.fun 6H paper bot: launch sniper on the agent-fun/replay/v2 wire.

Strategy (designed from the kit's own dev dataset, 24h / 1222 mints):
  - The whole game is the first seconds. A mint's price is a pure function
    of its bonding-curve reserves, so it only moves when trades happen, and
    the first trades are large: the first buy is often 1-5 SOL and the price
    is 1.2-3x launch by trade 5. Buying after the spike is buying the top:
    v1/v2 entered at trade 3-5 on a 1.25-1.5x spike and lost ~1.2 SOL,
    because the peak after the fill is only +10% (median) while the price
    retraces 22% within a minute. Even "confirmed" mints (30+ trades,
    1.5x+, 15+ buyers) retrace to half their entry price (median trough
    0.42-0.50x). There is no hold-and-wait edge here; the only edge is
    buying near launch and selling into the spike.
  - So: snipe the launch. Enter on trade 1-2, when the mint's cumulative
    buy volume first reaches 1 SOL and the price is still <=1.40x launch.
    The 1%-of-real-reserves size cap forces a small ticket (0.01-0.03 SOL),
    which is also the right size for a lottery ticket: mints whose first
    buy is >=0.5 SOL peak 1.36x (median) after entry, 41% reach 1.5x,
    21% reach 2x, 10% reach 3x.
  - Exits let winners run and cut losers fast: sell half at +30%, let the
    rest ride with a trailing stop (sell on a 20% pullback from the peak
    once up 30%), sell everything at +150%, hard stop at -7%, and a time
    stop (exit after ~120 slots unless up 5%). Holding to the end loses:
    runners retrace to ~36% of their peak and the median mint ends at 1.0x.
  - Sells use a wide 50% slippage allowance: an exit must execute even in
    a crash. v3 used 10% and 18k sells were rejected for slippage while
    positions bled; getting out beats getting a good price. A rejected
    or failed sell puts its mint on a short retry cooldown instead of
    spamming orders every batch.
  - At most 5 open positions, at most one entry per mint, and a drawdown
    brake that halts new entries at -12% equity from the peak until a
    recovery to -5%.
  - Fees decide the sizing: every order pays 105k lamports tx fees plus
    ~1.25% curve fees, so a round trip needs roughly +5% gross to profit;
    the 0.01 SOL floor keeps the fixed tx fee near 1% of the trade.

Determinism: pure integer math, no clock, no environment, no randomness.
Every decision comes from the hello/batch state the shim keeps (hello,
batch, orders, slot), so two executions produce byte-identical replies.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

LAMPORTS_PER_SOL = 1_000_000_000
BPS = 10_000

# --- strategy constants (lamports / basis points / slots) -------------------
BUY_SIZE = 30_000_000            # 0.03 SOL max per snipe
MIN_BUY = 10_000_000             # 0.01 SOL: the round-trip bar, and the
                                 # smallest ticket worth the fixed tx fee
SNIPE_MIN_BUY_VOL = 1_000_000_000    # enter once cumulative buys reach 1 SOL
SNIPE_MAX_TRADES = 2             # ... and no later than the 2nd trade
SNIPE_MAX_MULT_BPS = 14_000      # price <= 1.40x launch at entry
SNIPE_MIN_REAL_QUOTE = 1_000_000_000  # >= 1 SOL of real quote reserves
TAKE_PROFIT_BPS = 13_000         # sell half at +30% vs cost
HARD_TAKE_PROFIT_BPS = 25_000    # sell everything at +150% vs cost
TRAIL_ARM_BPS = 13_000           # arm the trailing stop once up 30%
TRAIL_DROP_BPS = 8_000           # sell on a 20% pullback from the peak
STOP_LOSS_BPS = 9_300            # sell all at -7% vs cost: the fade is fast
                               # (median position is below entry within a
                               # minute), so cut losers earlier; the fill
                               # lands ~2 slots later and worse, so the
                               # realized loss is nearer -10%
TIME_STOP_SLOTS = 120            # ~48 seconds of slots
TIME_STOP_MIN_BPS = 10_500       # time stop only when up less than 5%
DRAW_DOWN_BRAKE_BPS = 8_800      # halt entries at -12% equity from peak
DRAW_DOWN_RESUME_BPS = 9_500     # resume entries at -5% equity from peak
BUY_SLIPPAGE_BPS = 2_000         # 20% on buys: the launch price moves fast
SELL_SLIPPAGE_BPS = 5_000        # 50% on sells: an exit must execute even in
                               # a crash. v3 used 10% and 18k sells were
                               # rejected for slippage while positions bled;
                               # getting out beats getting a good price
SELL_RETRY_COOLDOWN_SLOTS = 10   # after a sell is rejected or fails, wait
                               # this many slots before retrying it


class MintTrack:
    """Per-mint tape, built from the batch events the bot actually sees."""

    __slots__ = ("vq0", "vt0", "creator", "trades", "buy_vol", "sell_vol",
                 "complete", "traded")

    def __init__(self, vq0, vt0, creator):
        self.vq0 = vq0
        self.vt0 = vt0
        self.creator = creator
        self.trades = 0
        self.buy_vol = 0
        self.sell_vol = 0
        self.complete = False
        self.traded = False


class Strategy:
    def __init__(self):
        self.mints = {}          # mint -> MintTrack, first-seen order
        self.peak_bps = {}       # mint -> best value/cost bps since entry
        self.entry_slot = {}     # mint -> slot the position first appeared
        self.took_profit = set()  # mints whose first take-profit already fired
        self.peak_equity = 0     # best equity (lamports) seen so far
        self.braked = False      # drawdown brake on new entries
        self.sell_blocked_until = {}  # mint -> slot: retry cooldown after a
                                      # rejected or failed sell
        self.unexitable = set()  # mints whose sell was rejected for
                                 # max_order_size: the payout exceeds the
                                 # curve's real reserves, which waiting will
                                 # not fix (the end flatten writes such a
                                 # position off); never retry selling them

    # -- helpers ------------------------------------------------------------
    def price_mult_bps(self, track, curve):
        """Current price vs launch price, in basis points (integer math)."""
        if curve is None or curve.virtual_token_reserves == 0:
            return 0
        return (curve.virtual_quote_reserves * track.vt0 * BPS
                // (curve.virtual_token_reserves * track.vq0))

    def position_mult_bps(self, state, mint, holding):
        """Current marked value vs cost, in basis points (integer math)."""
        curve = state.curves.get(mint)
        if curve is None or holding.cost_lamports <= 0:
            return 0
        value = holding.token_amount * curve.virtual_quote_reserves // curve.virtual_token_reserves
        return value * BPS // holding.cost_lamports

    def equity_lamports(self, state):
        """Cash plus marked value of every open position (lamports)."""
        total = state.cash
        for mint, holding in state.positions.items():
            curve = state.curves.get(mint)
            if curve is not None and curve.virtual_token_reserves > 0:
                total += holding.token_amount * curve.virtual_quote_reserves // curve.virtual_token_reserves
        return total

    # -- per-batch ----------------------------------------------------------
    def on_batch(self, state, batch):
        # 0. Read back this batch's fills: a rejected or failed sell puts
        #    its mint on a short retry cooldown instead of spamming orders,
        #    and a sell rejected for max_order_size marks the mint
        #    unexitable (its payout exceeds the curve's real reserves).
        for fill in batch["fills"]:
            if (fill.get("status") in ("rejected", "failed")
                    and fill.get("side") == "sell"):
                mint = fill["mint"]
                if fill.get("reason") == "max_order_size":
                    self.unexitable.add(mint)
                else:
                    self.sell_blocked_until[mint] = (
                        state.slot + SELL_RETRY_COOLDOWN_SLOTS)

        # 1. Fold this batch's events into the per-mint tape.
        active_mints = []
        for event in batch["events"]:
            kind = event["event"]
            mint = event["mint"]
            if kind == "CreateEvent":
                if mint not in self.mints:
                    self.mints[mint] = MintTrack(
                        int(event["virtual_quote_reserves"]),
                        int(event["virtual_token_reserves"]),
                        event["creator"])
            elif kind == "TradeEvent":
                track = self.mints.get(mint)
                if track is None:
                    # First seen through a trade: use its reserves as launch.
                    track = MintTrack(int(event["virtual_quote_reserves"]),
                                      int(event["virtual_token_reserves"]),
                                      event.get("creator", ""))
                    self.mints[mint] = track
                track.trades += 1
                amount = int(event["sol_amount"])
                if event["is_buy"]:
                    track.buy_vol += amount
                else:
                    track.sell_vol += amount
                active_mints.append(mint)
            elif kind == "CompleteEvent":
                track = self.mints.get(mint)
                if track is not None:
                    track.complete = True

        # 2. Drawdown brake from marked equity (hysteresis: on at -12%, off at -5%).
        equity = self.equity_lamports(state)
        if equity > self.peak_equity:
            self.peak_equity = equity
        if self.peak_equity > 0:
            if equity * BPS // self.peak_equity <= DRAW_DOWN_BRAKE_BPS:
                self.braked = True
            elif equity * BPS // self.peak_equity >= DRAW_DOWN_RESUME_BPS:
                self.braked = False

        orders = []
        max_open = state.hello["caps"]["max_open_positions"]
        tx_fee = state.tx_fee_lamports()

        # 3. Exits for every open position (skip one with a sell already
        #    pending, or one inside its post-rejection retry cooldown).
        pending_sell = set()
        for pending in state.pending.values():
            if pending.order["side"] == "sell":
                pending_sell.add(pending.order["mint"])
        for mint, holding in state.positions.items():
            track = self.mints.get(mint)
            if track is None or mint in pending_sell:
                continue
            if mint in self.unexitable:
                continue
            if state.slot < self.sell_blocked_until.get(mint, -1):
                continue
            mult = self.position_mult_bps(state, mint, holding)
            if mult <= 0:
                continue
            peak = self.peak_bps.get(mint, mult)
            if mult > peak:
                peak = mult
                self.peak_bps[mint] = peak
            if mint not in self.entry_slot:
                self.entry_slot[mint] = state.slot
            if mult >= HARD_TAKE_PROFIT_BPS:
                # Moonshot: take all of it rather than watch it retrace.
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": holding.token_amount,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
            elif mult >= TAKE_PROFIT_BPS and mint not in self.took_profit:
                # First take-profit: sell half, let the rest ride.
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": holding.token_amount // 2,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
                self.took_profit.add(mint)
            elif mult <= STOP_LOSS_BPS:
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": holding.token_amount,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
            elif peak >= TRAIL_ARM_BPS and mult * BPS // peak <= TRAIL_DROP_BPS:
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": holding.token_amount,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
            elif (state.slot - self.entry_slot[mint] > TIME_STOP_SLOTS
                    and mult < TIME_STOP_MIN_BPS):
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": holding.token_amount,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})

        # 4. Snipe entries: trade 1-2, cumulative buys >= 1 SOL, price <= 1.40x.
        if not self.braked:
            for mint in active_mints:
                if len(orders) >= state.hello["caps"]["max_orders_per_batch"]:
                    break
                if state.committed_position_count() + len(
                        [o for o in orders if o["side"] == "buy"]) >= max_open:
                    break
                track = self.mints.get(mint)
                if track is None or track.traded or track.complete:
                    continue
                if track.trades > SNIPE_MAX_TRADES:
                    continue
                if track.buy_vol < SNIPE_MIN_BUY_VOL:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if curve.real_quote_reserves < SNIPE_MIN_REAL_QUOTE:
                    continue
                mult = self.price_mult_bps(track, curve)
                if mult > SNIPE_MAX_MULT_BPS:
                    continue
                cap = state.max_buy_lamports(mint)
                size = BUY_SIZE if BUY_SIZE < cap else cap
                if size < MIN_BUY:
                    continue
                if state.free_cash_lamports() - sum(
                        o.get("quote_lamports", 0) for o in orders) < size + tx_fee:
                    continue
                orders.append({"side": "buy", "mint": mint,
                               "quote_lamports": size,
                               "max_slippage_bps": BUY_SLIPPAGE_BPS})
                track.traded = True

        # 5. Drop bookkeeping for positions that are gone.
        for mint in list(self.peak_bps):
            if mint not in state.positions:
                del self.peak_bps[mint]
        for mint in list(self.entry_slot):
            if mint not in state.positions:
                del self.entry_slot[mint]
        for mint in list(self.took_profit):
            if mint not in state.positions:
                self.took_profit.discard(mint)

        return orders


STRATEGY = Strategy()


def on_batch(state, batch):
    return STRATEGY.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
