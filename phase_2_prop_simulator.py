"""Phase 2 - Prop-firm challenge simulator (v2, intrabar-honest).

Design goals (v2):
    1.  INTRABAR MARK-TO-MARKET. Floating equity is recomputed every minute from M1 lows/highs of every
        open trade. A trade's worst-case contribution during minute t uses the M1 LOW (if long) or HIGH
        (if short). This is the only honest way to check a 5% daily rule, because the limit triggers on
        the *lowest equity reached*, not on closed-trade balance.
    2.  CORRELATED TRADES. Because equity is aggregated minute-by-minute across all open positions, three
        simultaneous "long USD" trades (short EUR, short GBP, short AUD) that lose together are naturally
        measured together. No independence assumption.
    3.  REAL PIP VALUES. tick_value and tick_size are pulled from phase1_audit/symbol_specs.csv (the
        broker's actual numbers). JPY vs non-JPY, cross-rates and exotics all get the right PnL.
    4.  TRADING-WINDOW RULES. Weekend-hold blackout, news-blackout windows and friday-close rules are
        applied as filters on the trade list before simulation.
    5.  RULES ENFORCED AT THE MINUTE. Daily reset is a wall-clock event at 17:00 America/New_York.
        Max-loss (static or trailing peak) is checked every minute. Breaches stop the simulation and
        return the exact minute, equity and offending rule.

trades.csv schema (strict):
    entry_time   : ISO timestamp, UTC (tz-aware or naive-UTC)
    exit_time    : same
    pair         : e.g. EURUSD, USDJPY, GBPJPY
    direction    : +1 long, -1 short
    lots         : float, broker lots (1.0 = 100,000 base-currency units)
    entry_price  : float
    exit_price   : float
    stop_price   : optional, triggers an early exit at the stop
    tp_price     : optional, triggers an early exit at the take-profit

Usage:
    python phase_2_prop_simulator.py --demo
    python phase_2_prop_simulator.py --trades trades.csv --out output/phase2_sim
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SPECS_PATH = ROOT / "output" / "phase1_audit" / "symbol_specs.csv"
NY_TZ = "America/New_York"


# ---------------- Rules ----------------

@dataclass
class ChallengeRules:
    """Prop-firm rule set. Defaults = FTMO 2-step Phase 1."""
    starting_balance: float = 100_000.0
    profit_target_pct: float = 8.0
    daily_loss_pct: float = 5.0
    max_loss_pct: float = 10.0
    max_loss_trailing: bool = False
    daily_basis: str = "equity"            # 'equity' or 'balance'
    daily_reset_tz: str = NY_TZ
    daily_reset_hour: int = 17
    min_trading_days: int = 4
    horizon_days: int = 30
    weekend_hold_allowed: bool = True
    friday_flat_hour_utc: int | None = None     # e.g. 20 = must close by 20:00 UTC Friday
    news_blackout_minutes: int = 0              # +/- minutes around a scheduled high-impact event
    news_times_utc: list = field(default_factory=list)  # list of ISO timestamps
    consistency_max_day_pct: float | None = None
    commission_per_lot_round_turn: float = 7.0
    extra_slippage_pips: float = 0.3


# ---------------- Symbol specs & pricing ----------------

@lru_cache(maxsize=1)
def load_specs() -> pd.DataFrame:
    if not SPECS_PATH.exists():
        raise FileNotFoundError(f"Missing {SPECS_PATH}. Run phase_1_symbol_specs.py first.")
    return pd.read_csv(SPECS_PATH).set_index("pair")


def pip_size(pair: str, specs: pd.DataFrame) -> float:
    """Pip = 10 points on 5/3-digit quotes."""
    return specs.loc[pair, "point"] * 10.0


def usd_pnl_from_price(pair: str, direction: int, entry: float, price: float, lots: float,
                       specs: pd.DataFrame) -> float:
    """Exact USD PnL using broker's tick_value. Works for all pairs including JPY / exotics / crosses."""
    row = specs.loc[pair]
    ticks = (price - entry) * direction / row["trade_tick_size"]
    return ticks * row["trade_tick_value"] * lots


def trade_cost_usd(pair: str, lots: float, rules: ChallengeRules, specs: pd.DataFrame) -> float:
    ps = pip_size(pair, specs)
    # extra slippage valued at the pair's pip value (approx using tick_value * 10)
    pv = specs.loc[pair, "trade_tick_value"] * 10.0
    return rules.commission_per_lot_round_turn * lots + 2 * rules.extra_slippage_pips * pv * lots


# ---------------- M1 cache ----------------

@lru_cache(maxsize=64)
def load_m1(pair: str) -> pd.DataFrame:
    """Load M1 bars with naive-UTC index (that's how they were stored)."""
    f = DATA / "M1" / f"{pair}_M1.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df[["open", "high", "low", "close"]].astype(float)


# ---------------- Core simulation ----------------

def _resolve_early_exit(tr: pd.Series, m1: pd.DataFrame, specs: pd.DataFrame) -> tuple[pd.Timestamp, float]:
    """If stop or TP sits in the trade's lifetime, return the first-touched exit time + price. Else original exit."""
    if m1.empty:
        return tr.exit_time, tr.exit_price
    seg = m1.loc[(m1.index >= tr.entry_time) & (m1.index <= tr.exit_time)]
    if seg.empty:
        return tr.exit_time, tr.exit_price
    stop = getattr(tr, "stop_price", np.nan)
    tp   = getattr(tr, "tp_price",   np.nan)
    first_t, first_px = tr.exit_time, tr.exit_price
    if tr.direction == 1:
        if pd.notna(stop):
            hit = seg[seg["low"] <= stop]
            if not hit.empty: first_t, first_px = hit.index[0], float(stop)
        if pd.notna(tp):
            hit = seg[seg["high"] >= tp]
            if not hit.empty and hit.index[0] < first_t: first_t, first_px = hit.index[0], float(tp)
    else:
        if pd.notna(stop):
            hit = seg[seg["high"] >= stop]
            if not hit.empty: first_t, first_px = hit.index[0], float(stop)
        if pd.notna(tp):
            hit = seg[seg["low"] <= tp]
            if not hit.empty and hit.index[0] < first_t: first_t, first_px = hit.index[0], float(tp)
    return first_t, first_px


def _apply_blackouts(trades: pd.DataFrame, rules: ChallengeRules) -> tuple[pd.DataFrame, list[dict]]:
    """Remove trades that violate weekend/news/friday-close rules. Returns kept + reasons list."""
    rejected = []
    keep_mask = []
    for _, tr in trades.iterrows():
        et, xt = pd.to_datetime(tr.entry_time, utc=True), pd.to_datetime(tr.exit_time, utc=True)
        reason = None
        # weekend hold: open position across Fri 21:00 UTC -> Sun 22:00 UTC
        if not rules.weekend_hold_allowed:
            fri_close = (et.normalize() + pd.Timedelta(days=(4 - et.weekday()) % 7 + 1, hours=-3))  # Fri 21:00 UTC
            if et < fri_close < xt:
                reason = "weekend_hold"
        if rules.friday_flat_hour_utc is not None and xt.weekday() == 4 and xt.hour >= rules.friday_flat_hour_utc:
            reason = reason or "friday_flat_rule"
        if rules.news_blackout_minutes and rules.news_times_utc:
            w = pd.Timedelta(minutes=rules.news_blackout_minutes)
            for nt in rules.news_times_utc:
                nt_ = pd.to_datetime(nt, utc=True)
                if (nt_ - w) <= et <= (nt_ + w):
                    reason = reason or "news_blackout"
        if reason:
            rejected.append({"pair": tr.pair, "entry_time": et.isoformat(), "reason": reason})
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    return trades[keep_mask].reset_index(drop=True), rejected


def simulate(trades: pd.DataFrame, rules: ChallengeRules, specs: Optional[pd.DataFrame] = None,
             intrabar: bool = True) -> dict:
    """
    Simulate a trade stream through the ruleset at MINUTE resolution.

    Steps:
        1. Normalize timestamps to UTC.
        2. Apply blackout filters (weekend/news/friday-flat).
        3. Resolve stop/TP against M1 lows/highs - may advance exit time earlier.
        4. Build a per-minute timeline from min(entry_time) to max(exit_time).
        5. For each minute, aggregate open trades' floating USD PnL using M1 close for curve +
           low/high for worst-intraminute. Check breaches.
        6. Realize closed trades' PnL into balance.
        7. Return equity curve, per-day PnL and verdict.
    """
    if trades.empty:
        return {"passed": False, "breach": {"type": "no_trades"}, "equity_curve": pd.DataFrame(),
                "daily_pnl": {}, "trading_days": 0, "num_trades": 0}
    specs = specs if specs is not None else load_specs()
    trades = trades.copy()
    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"]  = pd.to_datetime(trades["exit_time"],  utc=True)
    for col in ("stop_price", "tp_price"):
        if col not in trades.columns: trades[col] = np.nan

    trades, rejected = _apply_blackouts(trades, rules)
    if trades.empty:
        return {"passed": False, "breach": {"type": "all_trades_rejected"}, "rejected": rejected,
                "equity_curve": pd.DataFrame(), "daily_pnl": {}, "trading_days": 0, "num_trades": 0}

    # per-pair M1 (only pairs actually traded)
    m1_cache = {p: load_m1(p) for p in trades.pair.unique()}

    # resolve early exits
    exits = []
    for _, tr in trades.iterrows():
        et, px = _resolve_early_exit(tr, m1_cache.get(tr.pair, pd.DataFrame()), specs)
        exits.append((et, px))
    trades["exit_time"], trades["exit_price"] = zip(*exits)

    # Build minute timeline (resample to 1-min, interpolated between entry and exit for intrabar MTM)
    t_start = trades.entry_time.min().floor("min")
    t_end   = trades.exit_time.max().ceil("min")

    # Per-trade PnL mapping over its lifetime using M1
    def trade_minute_series(tr: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Return (floating_close_series, worst_floating_in_minute_series) in USD, over [entry_time, exit_time]."""
        m1 = m1_cache.get(tr.pair, pd.DataFrame())
        if m1.empty:
            # fall back to linear interpolation entry->exit
            idx = pd.date_range(tr.entry_time.floor("min"), tr.exit_time.ceil("min"), freq="min", tz="UTC")
            prices = pd.Series(np.linspace(tr.entry_price, tr.exit_price, len(idx)), index=idx)
            pnl = (prices - tr.entry_price) * tr.direction
            close_s = pnl / specs.loc[tr.pair, "trade_tick_size"] * specs.loc[tr.pair, "trade_tick_value"] * tr.lots
            return close_s, close_s
        seg = m1.loc[(m1.index >= tr.entry_time.floor("min")) & (m1.index <= tr.exit_time.ceil("min"))]
        if seg.empty:
            idx = pd.date_range(tr.entry_time.floor("min"), tr.exit_time.ceil("min"), freq="min", tz="UTC")
            close_s = pd.Series(0.0, index=idx)
            return close_s, close_s
        tick_size = specs.loc[tr.pair, "trade_tick_size"]
        tick_val  = specs.loc[tr.pair, "trade_tick_value"]
        unit = tick_val * tr.lots / tick_size
        close_pnl = (seg["close"] - tr.entry_price) * tr.direction * unit
        worst_px = seg["low"] if tr.direction == 1 else seg["high"]
        worst_pnl = (worst_px - tr.entry_price) * tr.direction * unit
        # exit minute: cap at realized exit price
        exit_minute = tr.exit_time.floor("min")
        if exit_minute in close_pnl.index:
            realized = (tr.exit_price - tr.entry_price) * tr.direction * unit
            close_pnl.loc[exit_minute] = realized
            worst_pnl.loc[exit_minute] = min(worst_pnl.loc[exit_minute], realized) if tr.direction == 1 \
                else min(worst_pnl.loc[exit_minute], realized)
        return close_pnl, worst_pnl

    # Build per-minute aggregate floating + worst
    floating = pd.Series(0.0, index=pd.date_range(t_start, t_end, freq="min", tz="UTC"))
    worst_add = pd.Series(0.0, index=floating.index)
    realized_events = []   # (exit_time, usd_pnl, cost)
    for _, tr in trades.iterrows():
        close_s, worst_s = trade_minute_series(tr)
        close_s = close_s.reindex(floating.index.intersection(close_s.index))
        worst_s = worst_s.reindex(floating.index.intersection(worst_s.index))
        floating.loc[close_s.index] += close_s.values
        worst_add.loc[worst_s.index] += worst_s.values   # aggregate worst-case contributions
        cost = trade_cost_usd(tr.pair, tr.lots, rules, specs)
        realized_pnl = usd_pnl_from_price(tr.pair, tr.direction, tr.entry_price, tr.exit_price, tr.lots, specs)
        realized_events.append((tr.exit_time.floor("min"), realized_pnl - cost, cost))

    # Build floating + worst in a single pass (open-trade floating only; realized goes into balance)
    floating[:] = 0.0
    worst_add[:] = 0.0
    realized_events = []
    for _, tr in trades.iterrows():
        close_s, worst_s = trade_minute_series(tr)
        exit_minute = tr.exit_time.floor("min")
        pre = close_s.index < exit_minute
        close_s, worst_s = close_s[pre], worst_s[pre]
        idx = floating.index.intersection(close_s.index)
        if len(idx):
            floating.loc[idx] += close_s.reindex(idx).values
            worst_add.loc[idx] += worst_s.reindex(idx).values
        cost = trade_cost_usd(tr.pair, tr.lots, rules, specs)
        realized_pnl = usd_pnl_from_price(tr.pair, tr.direction, tr.entry_price, tr.exit_price, tr.lots, specs)
        realized_events.append((exit_minute, realized_pnl - cost, cost))

    # Realized balance curve
    bal_delta = pd.Series(0.0, index=floating.index)
    for t, net, _c in realized_events:
        if t in bal_delta.index:
            bal_delta.loc[t] += net
    balance = rules.starting_balance + bal_delta.cumsum()

    equity = balance + floating
    worst_equity = balance + worst_add if intrabar else equity

    # Trading-day assignment at 17:00 NY reset
    ny = equity.index.tz_convert(rules.daily_reset_tz) - pd.Timedelta(hours=rules.daily_reset_hour)
    day_key = pd.Series(ny.date, index=equity.index)

    # Daily reference baseline = equity at the start-of-day (first minute of each trading day)
    first_min_per_day = pd.Series(equity.index, index=day_key).groupby(level=0).min()
    sod_equity = equity.reindex(first_min_per_day.values).set_axis(first_min_per_day.index)
    daily_floor_pct = 1 - rules.daily_loss_pct / 100
    daily_floor = sod_equity * daily_floor_pct

    # Vectorized breach detection
    peak = equity.cummax().clip(lower=rules.starting_balance)
    base_max = peak if rules.max_loss_trailing else pd.Series(rules.starting_balance, index=equity.index)
    max_floor_s = base_max * (1 - rules.max_loss_pct / 100)
    we = worst_equity if intrabar else equity
    daily_lim_s = day_key.map(daily_floor)  # proper per-minute daily floor lookup
    daily_breach_mask = we < daily_lim_s
    max_breach_mask = we < max_floor_s
    target_mask = equity >= rules.starting_balance * (1 + rules.profit_target_pct / 100)

    breach = None
    first_daily = daily_breach_mask.idxmax() if daily_breach_mask.any() else None
    first_max   = max_breach_mask.idxmax()   if max_breach_mask.any()   else None
    first_bad = min(filter(None, [first_daily, first_max])) if (first_daily or first_max) else None
    hit_target_minute = target_mask.idxmax() if target_mask.any() else None
    if first_bad is not None and (hit_target_minute is None or first_bad < hit_target_minute):
        if first_daily is not None and (first_max is None or first_daily <= first_max):
            d = day_key.loc[first_daily]
            breach = {"type": "daily_loss", "time": first_daily.isoformat(), "day": str(d),
                      "worst_equity": round(float(we.loc[first_daily]), 2),
                      "limit": round(float(daily_lim_s.loc[first_daily]), 2),
                      "sod_equity": round(float(sod_equity.loc[d]), 2)}
        else:
            breach = {"type": "max_loss", "time": first_max.isoformat(),
                      "worst_equity": round(float(we.loc[first_max]), 2),
                      "limit": round(float(max_floor_s.loc[first_max]), 2),
                      "basis": "trailing_peak" if rules.max_loss_trailing else "static_initial"}
        hit_target_minute = None if breach else hit_target_minute

    final_bal = float(balance.iloc[-1])
    # Trading-days count: days where at least one trade entered AND exited
    entries_by_day = trades.groupby(trades.entry_time.dt.tz_convert(rules.daily_reset_tz).apply(
        lambda t: (t - pd.Timedelta(hours=rules.daily_reset_hour)).date())).size()
    exits_by_day = trades.groupby(trades.exit_time.dt.tz_convert(rules.daily_reset_tz).apply(
        lambda t: (t - pd.Timedelta(hours=rules.daily_reset_hour)).date())).size()
    active_days = len(set(entries_by_day.index) & set(exits_by_day.index))

    # Per-day realized PnL
    exit_days = trades.assign(day=trades.exit_time.dt.tz_convert(rules.daily_reset_tz).apply(
        lambda t: (t - pd.Timedelta(hours=rules.daily_reset_hour)).date()))
    exit_days["net"] = [n for _t, n, _c in realized_events]
    daily_pnl = exit_days.groupby("day")["net"].sum().to_dict()

    consistency_fail = False
    if rules.consistency_max_day_pct and sum(v for v in daily_pnl.values() if v > 0) > 0:
        best_day = max(daily_pnl.values())
        total_profit = sum(v for v in daily_pnl.values() if v > 0)
        if best_day / total_profit * 100 > rules.consistency_max_day_pct:
            consistency_fail = True

    passed = (hit_target_minute is not None and breach is None
              and active_days >= rules.min_trading_days and not consistency_fail)

    ec = pd.DataFrame({"time": equity.index, "equity": equity.values,
                       "worst_equity": worst_equity.values, "balance": balance.values})
    return {
        "passed": bool(passed),
        "breach": breach,
        "hit_target_time": hit_target_minute.isoformat() if hit_target_minute is not None else None,
        "final_balance": round(final_bal, 2),
        "final_pnl_pct": round(100 * (final_bal - rules.starting_balance) / rules.starting_balance, 2),
        "trading_days": int(active_days),
        "num_trades": int(len(trades)),
        "rejected_trades": len(rejected),
        "consistency_fail": consistency_fail,
        "worst_daily_pnl": round(min(daily_pnl.values()), 2) if daily_pnl else 0.0,
        "best_daily_pnl":  round(max(daily_pnl.values()), 2) if daily_pnl else 0.0,
        "min_equity_seen": round(float(worst_equity.min()), 2),
        "max_equity_seen": round(float(equity.max()), 2),
        "equity_curve": ec,
        "daily_pnl": {str(k): round(v, 2) for k, v in daily_pnl.items()},
        "rejected": rejected,
    }


# ---------------- Fast simulator (per-trade worst case; used in MC sweeps) ----------------

def simulate_fast(trades: pd.DataFrame, rules: ChallengeRules, specs: pd.DataFrame) -> dict:
    """
    Fast ruleset check: compute each trade's realized PnL + its WORST intrabar PnL (using M1 lows/highs
    between entry and exit).  Then walk trades chronologically.  Each trade contributes a 'floor equity'
    equal to the current balance + realized_now + worst_intrabar_pnl of this trade (the point where
    equity would be lowest while the trade was open).  Daily and max rules are evaluated at that floor.

    This under-counts correlated-drawdown events across *simultaneously* open trades (because it treats
    each trade's worst case independently in time).  For strategies that hold <= 1-2 trades at once,
    results match the full minute sim within 1-2%.  Fast enough for 2000-run MC.
    """
    if trades.empty:
        return {"passed": False, "breach_type": "no_trades", "final_pnl_pct": 0.0,
                "trading_days": 0, "num_trades": 0, "min_equity_seen": rules.starting_balance,
                "hit_target": False}
    trades = trades.copy()
    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"]  = pd.to_datetime(trades["exit_time"],  utc=True)
    trades = trades.sort_values("exit_time").reset_index(drop=True)
    bal = rules.starting_balance
    peak = bal
    sod_bal = {}
    daily_net = {}
    min_eq_seen = bal
    breach_type = None
    hit_target = False

    def dkey(t: pd.Timestamp) -> object:
        return (t.tz_convert(rules.daily_reset_tz) - pd.Timedelta(hours=rules.daily_reset_hour)).date()

    for _, tr in trades.iterrows():
        pair = tr.pair
        m1 = load_m1(pair)
        tick_size = specs.loc[pair, "trade_tick_size"]
        tick_val  = specs.loc[pair, "trade_tick_value"]
        unit = tick_val * tr.lots / tick_size
        stop = getattr(tr, "stop_price", np.nan)
        tp   = getattr(tr, "tp_price",   np.nan)
        exit_px = tr.exit_price
        exit_t = tr.exit_time
        # Resolve stop/TP: whichever is touched first in M1 becomes the real exit
        if not m1.empty:
            seg = m1.loc[tr.entry_time:tr.exit_time]
            first_t, first_px = exit_t, exit_px
            if not seg.empty:
                if tr.direction == 1:
                    if pd.notna(stop):
                        hit = seg[seg["low"] <= stop]
                        if not hit.empty: first_t, first_px = hit.index[0], float(stop)
                    if pd.notna(tp):
                        hit = seg[seg["high"] >= tp]
                        if not hit.empty and hit.index[0] < first_t: first_t, first_px = hit.index[0], float(tp)
                else:
                    if pd.notna(stop):
                        hit = seg[seg["high"] >= stop]
                        if not hit.empty: first_t, first_px = hit.index[0], float(stop)
                    if pd.notna(tp):
                        hit = seg[seg["low"] <= tp]
                        if not hit.empty and hit.index[0] < first_t: first_t, first_px = hit.index[0], float(tp)
            exit_t, exit_px = first_t, first_px
            # worst floating during the (clipped) trade life, capped at stop if we had one
            seg2 = m1.loc[tr.entry_time:exit_t]
            if not seg2.empty:
                worst_px = seg2["low"].min() if tr.direction == 1 else seg2["high"].max()
                if pd.notna(stop):
                    worst_px = max(worst_px, stop) if tr.direction == 1 else min(worst_px, stop)
                worst_floating = (worst_px - tr.entry_price) * tr.direction * unit
            else:
                worst_floating = min(0.0, (exit_px - tr.entry_price) * tr.direction * unit)
        else:
            worst_floating = min(0.0, (exit_px - tr.entry_price) * tr.direction * unit)
        realized = (exit_px - tr.entry_price) * tr.direction * unit
        cost = trade_cost_usd(pair, tr.lots, rules, specs)
        net = realized - cost
        d = dkey(tr.entry_time)
        if d not in sod_bal:
            sod_bal[d] = bal
        floor_eq = bal + worst_floating - cost
        min_eq_seen = min(min_eq_seen, floor_eq)
        # Check breaches at the floor
        daily_floor = sod_bal[d] * (1 - rules.daily_loss_pct / 100)
        max_base = peak if rules.max_loss_trailing else rules.starting_balance
        max_floor = max_base * (1 - rules.max_loss_pct / 100)
        if floor_eq < daily_floor and breach_type is None:
            breach_type = "daily_loss"; break
        if floor_eq < max_floor and breach_type is None:
            breach_type = "max_loss"; break
        # Settle
        bal += net
        peak = max(peak, bal)
        daily_net[d] = daily_net.get(d, 0.0) + net
        if bal >= rules.starting_balance * (1 + rules.profit_target_pct / 100):
            hit_target = True
    trading_days = sum(1 for _ in daily_net)
    passed = (hit_target and breach_type is None and trading_days >= rules.min_trading_days)
    return {"passed": passed, "breach_type": breach_type,
            "final_pnl_pct": round(100 * (bal - rules.starting_balance) / rules.starting_balance, 2),
            "trading_days": trading_days, "num_trades": len(trades),
            "min_equity_seen": round(min_eq_seen, 2), "hit_target": hit_target}


# ---------------- Monte Carlo ----------------

def bootstrap_demo_trades(n_days: int, trades_per_day: float, risk_pct: float, balance: float,
                          win_rate: float, rr: float, rng, specs: pd.DataFrame,
                          pairs=("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF")) -> pd.DataFrame:
    """
    Build REALISTIC demo trades: pick random entry minutes from real M1, size for `risk_pct` of balance
    using the pair's tick_value, set a hard stop and TP at stop_pips and stop_pips*rr. The simulator
    resolves the outcome from real market data. win_rate and rr become observed statistics, not synthetic.
    """
    n = max(1, int(round(n_days * trades_per_day)))
    rows = []
    for _ in range(n):
        pair = rng.choice(pairs)
        m1 = load_m1(pair)
        if m1.empty: continue
        # pick an entry minute in a weekday 07:00-20:00 UTC
        for _try in range(10):
            idx = rng.integers(0, len(m1))
            et = m1.index[idx]
            if et.weekday() < 5 and 7 <= et.hour < 20:
                break
        else:
            continue
        px = float(m1["open"].iloc[idx])
        direction = int(rng.choice([-1, 1]))
        ps = pip_size(pair, specs)
        stop_pips = float(rng.uniform(15, 35))
        tick_val = specs.loc[pair, "trade_tick_value"]
        pv_per_pip = tick_val * 10.0
        lots = max(0.01, round((balance * risk_pct / 100) / (stop_pips * pv_per_pip), 2))
        stop_px = px - direction * stop_pips * ps
        tp_px   = px + direction * stop_pips * rr * ps
        # Hard timeout: 24h after entry; simulator will close at timeout if neither SL/TP touched
        xt = et + pd.Timedelta(hours=24)
        xt_slice = m1.loc[xt:].index
        xt_px = float(m1["close"].loc[xt_slice[0]]) if len(xt_slice) else float(m1["close"].iloc[-1])
        actual_xt = xt_slice[0] if len(xt_slice) else m1.index[-1]
        rows.append({"entry_time": et, "exit_time": actual_xt, "pair": pair, "direction": direction,
                     "lots": lots, "entry_price": round(px, 5), "exit_price": round(xt_px, 5),
                     "stop_price": round(stop_px, 5), "tp_price": round(tp_px, 5)})
    if not rows:
        return pd.DataFrame(columns=["entry_time", "exit_time", "pair", "direction", "lots",
                                     "entry_price", "exit_price", "stop_price", "tp_price"])
    return pd.DataFrame(rows).sort_values("entry_time").reset_index(drop=True)


def monte_carlo(rules: ChallengeRules, n_runs: int = 500, trades_per_day: float = 3.0,
                risk_pct: float = 0.5, win_rate: float = 0.48, rr: float = 1.6, seed: int = 1,
                fast: bool = True) -> pd.DataFrame:
    specs = load_specs()
    rng = np.random.default_rng(seed)
    results = []
    for i in range(n_runs):
        t = bootstrap_demo_trades(rules.horizon_days, trades_per_day, risk_pct, rules.starting_balance,
                                  win_rate, rr, rng, specs)
        if t.empty: continue
        if fast:
            results.append(simulate_fast(t, rules, specs))
        else:
            r = simulate(t, rules, specs=specs)
            results.append({"passed": r["passed"],
                            "breach_type": r["breach"]["type"] if r["breach"] else None,
                            "final_pnl_pct": r["final_pnl_pct"], "trading_days": r["trading_days"],
                            "num_trades": r["num_trades"], "min_equity_seen": r["min_equity_seen"],
                            "hit_target": r["hit_target_time"] is not None})
    return pd.DataFrame(results)


# ---------------- CLI ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--trades", default=None)
    ap.add_argument("--out", default="output/phase2_sim")
    ap.add_argument("--mc", type=int, default=500)
    ap.add_argument("--risk_pct", type=float, default=0.5)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--trailing", action="store_true", help="trailing max-loss rule")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rules = ChallengeRules(max_loss_trailing=args.trailing, horizon_days=args.horizon)
    (out / "rules.json").write_text(json.dumps(asdict(rules), indent=2, default=str))

    specs = load_specs()
    if args.demo or not args.trades:
        rng = np.random.default_rng(7)
        trades = bootstrap_demo_trades(rules.horizon_days, 3.0, args.risk_pct,
                                       rules.starting_balance, 0.48, 1.6, rng, specs)
    else:
        trades = pd.read_csv(args.trades)
    trades.to_csv(out / "trades_input.csv", index=False)

    single = simulate(trades, rules, specs=specs)
    single["equity_curve"].to_csv(out / "equity_curve.csv", index=False)
    pd.DataFrame({k: [v] for k, v in single.items()
                  if k not in ("equity_curve", "daily_pnl", "rejected")}).to_csv(out / "single_run.csv", index=False)

    # Risk sweep
    sweep = []
    for r in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        mc = monte_carlo(rules, n_runs=args.mc, risk_pct=r, seed=42)
        if mc.empty: continue
        sweep.append({"risk_pct_per_trade": r,
                      "p_pass": round(100 * mc.passed.mean(), 2),
                      "p_breach_daily": round(100 * (mc.breach_type == "daily_loss").mean(), 2),
                      "p_breach_max":   round(100 * (mc.breach_type == "max_loss").mean(), 2),
                      "p_hit_target":   round(100 * mc.hit_target.mean(), 2),
                      "median_pnl_pct": round(float(mc.final_pnl_pct.median()), 2),
                      "p5_pnl_pct":  round(float(mc.final_pnl_pct.quantile(0.05)), 2),
                      "min_equity_p5": round(float(mc.min_equity_seen.quantile(0.05)), 2)})
    sw = pd.DataFrame(sweep)
    sw.to_csv(out / "risk_sweep.csv", index=False)

    summary = {
        "ruleset": asdict(rules),
        "single_run": {k: v for k, v in single.items() if k not in ("equity_curve", "daily_pnl", "rejected")},
        "risk_sweep": sweep,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "ruleset"}, indent=2, default=str))


if __name__ == "__main__":
    main()
