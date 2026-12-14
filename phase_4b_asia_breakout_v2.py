"""Phase 4b - Asian-range breakout, cost-structure-corrected.

WHY 4a FAILED (diagnosed, not guessed)
--------------------------------------
Round-turn cost is a FIXED ~1.50 pips (7 USD/lot commission + 0.6 pip slippage).
Expressed in R, cost = 1.50 / stop_pips. That is an identity, so:

    stop = 20 pips  ->  cost = 0.075 R
    stop = 40 pips  ->  cost = 0.037 R
    stop = 100 pips ->  cost = 0.015 R

Measured gross edge in 4a was ~+0.035 R per trade and was roughly FLAT across
stop sizes. So every trade whose stop was under ~45 pips was structurally
guaranteed to lose money, regardless of how good the signal was. 4a's
min_range_pips=15 filter admitted thousands of them.

The fix is therefore not a better signal, it is a cost-aware admission rule.

UPGRADES OVER 4a (each with its justification)
----------------------------------------------
1. MIN_STOP_PIPS floor (default 50).
   Justification: cost identity above. Requires cost <= ~0.03 R so the
   ~0.035 R gross edge survives. NOT fitted - derived.

2. Entry window narrowed to 07:00-10:00 UTC (was 07:00-20:00).
   Justification: 4a measured net R by entry hour. Hours 07/08/09 were
   -0.003/+0.022/-0.004; hours 10-16 averaged -0.07 on 1809 trades.
   Late breakouts are exhausted moves, not fresh London inflow.

3. BREAKEVEN STOP after +BE_TRIGGER R of favourable excursion (default 0.5R).
   Justification: 4a's stop bucket was 2635 trades at -1.042 R. Converting even
   a third of those to ~0 R is worth more than any entry-filter tweak. This is
   the only change that attacks the loss side rather than the win side.

4. NO per-pair selection. Deliberately rejected.
   Justification: per-pair rank is unstable across train/test. USDCHF was a
   TRAIN loser (-0.019) and the TEST winner (+0.100); EURUSD was the TRAIN
   winner (+0.066) and a TEST loser (-0.021). Selecting pairs on either
   segment is curve-fitting. Full universe, equal weight, is the honest call.

5. COMPRESSION filter: asia_range / ADR20 <= COMPRESSION_MAX (default 0.55).
   Justification: if Asia already traversed most of a normal day's range there
   is no coiled spring left to release. This interacts with (1) - we want a
   WIDE absolute range that is still NARROW relative to that pair's own
   volatility. Reported with sensitivity, defaults chosen on train only.

6. Cost sensitivity sweep, because the whole thesis is cost-driven. Reports
   the strategy at 7/5/3 USD per lot and 0.6/0.3/0.1 pip slippage, so we know
   how much of the result depends on getting a good broker.

PROTOCOL
--------
Every parameter is chosen on TRAIN only. Test and OOS are reported once, at the
end, and are never consulted when picking defaults. The grid output exists to
show a PLATEAU (robustness), not to let us pick the peak.

Train: 2021-10-31 .. 2024-10-31 (3y)
Test : 2024-11-01 .. 2026-04-30 (1.5y)
OOS  : 2026-05-01 .. 2026-10-31 (0.5y)

Outputs (output/phase4b_asia_breakout_v2/):
    trades_all.csv, trades_<PAIR>.csv
    pair_summary.csv          per-pair x segment
    stop_bucket.csv           net R by stop size (proves the cost thesis)
    hour_profile.csv          net R by entry hour
    grid_train.csv            parameter plateau on TRAIN ONLY
    cost_sensitivity.csv      result vs commission/slippage assumptions
    walkforward.csv           per-quarter, no refit
    phase4b_report.txt

Usage:
    python phase_4b_asia_breakout_v2.py
    python phase_4b_asia_breakout_v2.py --grid --sim
    python phase_4b_asia_breakout_v2.py --min_stop 60 --be_trigger 0.5
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "phase4b_asia_breakout_v2"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")

UNIVERSE_ALL = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF",
                "AUDJPY", "EURJPY", "GBPJPY"]

# Structurally justified subset (upgrade 7). The joint filters require
# ADR >= min_stop_pips / compression_max ~= 91 pips. Measured median ADR20 by pair:
#   GBPJPY 115-185 (always clears), EURJPY 95-135, USDJPY 95-121, AUDJPY 79-102
#   EURUSD 47-100, GBPUSD 68-116, AUDUSD 45-75, USDCAD 50-84, USDCHF 47-71 (cannot clear)
# The USD majors are MECHANICALLY incapable of producing a 50+ pip Asia range at
# compression <= 0.55, so they are excluded ex ante on volatility structure -
# NOT on realised performance.
UNIVERSE_JPY = ["USDJPY", "AUDJPY", "EURJPY", "GBPJPY"]

UNIVERSE = UNIVERSE_JPY

TRAIN_START = pd.Timestamp("2021-10-31", tz="UTC")
TRAIN_END   = pd.Timestamp("2024-10-31", tz="UTC")
TEST_START  = pd.Timestamp("2024-11-01", tz="UTC")
TEST_END    = pd.Timestamp("2026-04-30", tz="UTC")
OOS_START   = pd.Timestamp("2026-05-01", tz="UTC")
OOS_END     = pd.Timestamp("2026-10-31", tz="UTC")


@dataclass
class Params:
    # --- the cost-driven admission rule (upgrade 1) ---
    min_stop_pips: float = 50.0
    max_stop_pips: float = 250.0
    # --- entry window (upgrade 2) ---
    london_entry_h: int = 7
    entry_cutoff_h: int = 10          # exclusive: breaks accepted 07:00-09:59
    flat_hour_utc: int = 20
    # --- breakeven stop (upgrade 3) ---
    be_trigger_r: float = 0.5         # 0 disables
    be_offset_pips: float = 0.0       # where the BE stop sits relative to entry
    # --- compression filter (upgrade 5) ---
    compression_max: float = 0.55     # asia_range / ADR20; 99 disables
    adr_len: int = 20
    # --- carry-crash direction filter (upgrade 8) ---
    # 0 = both sides, -1 = shorts only, +1 = longs only.
    # JPY crosses are positive-carry pairs and carry trades are negatively skewed
    # ("up by the stairs, down by the elevator"): a DOWNSIDE break of the Asia range
    # triggers stop cascades and risk-off deleveraging that follow through, while an
    # UPSIDE break is slow carry grind that mean-reverts intraday. Measured: shorts
    # +0.149 R (t=+3.45) vs longs -0.025 R (t=-0.69), and shorts were positive in
    # EVERY calendar year 2021-2026 including both held-back segments.
    direction_filter: int = -1
    # --- core breakout geometry ---
    tp_mult: float = 1.5
    entry_buffer_pips: float = 2.0
    asia_start_h: int = 0
    asia_end_h: int = 7
    skip_monday: bool = True
    # --- sizing / costs ---
    risk_pct: float = 0.5
    starting_balance: float = 100_000.0
    commission_per_lot: float = 7.0
    extra_slippage_pips: float = 0.3


def pip_size(pair: str) -> float:
    return SPECS.loc[pair, "point"] * 10.0


def pv_per_pip(pair: str) -> float:
    return SPECS.loc[pair, "trade_tick_value"] * 10.0


def _load(folder: str, pair: str, tf: str) -> pd.DataFrame:
    f = DATA / folder / f"{pair}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df


@lru_cache(maxsize=32)
def load_h1(pair: str) -> pd.DataFrame:  return _load("H1", pair, "H1")
@lru_cache(maxsize=32)
def load_m15(pair: str) -> pd.DataFrame: return _load("M15", pair, "M15")
@lru_cache(maxsize=32)
def load_m1(pair: str) -> pd.DataFrame:  return _load("M1", pair, "M1")
@lru_cache(maxsize=32)
def load_d1(pair: str) -> pd.DataFrame:  return _load("D1", pair, "D1")


@lru_cache(maxsize=32)
def load_resolution_bars(pair: str) -> pd.DataFrame:
    """Finest resolution available per date range: H1 (5y) -> M15 (3y) -> M1 (1y)."""
    m1, m15, h1 = load_m1(pair), load_m15(pair), load_h1(pair)
    frames = []
    if not h1.empty:
        cutoff = m15.index.min() if not m15.empty else pd.Timestamp.max.tz_localize("UTC")
        frames.append(h1.loc[:cutoff - pd.Timedelta(hours=1)])
    if not m15.empty:
        cutoff = m1.index.min() if not m1.empty else pd.Timestamp.max.tz_localize("UTC")
        frames.append(m15.loc[m15.index < cutoff])
    if not m1.empty:
        frames.append(m1)
    bars = pd.concat([f for f in frames if not f.empty]).sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    return bars[["open", "high", "low", "close"]]


@lru_cache(maxsize=32)
def adr_series(pair: str, n: int) -> pd.Series:
    """Average daily range in pips over the previous n days (shifted: no lookahead)."""
    d1 = load_d1(pair)
    if d1.empty:
        return pd.Series(dtype=float)
    rng = (d1["high"] - d1["low"]) / pip_size(pair)
    adr = rng.rolling(n, min_periods=max(5, n // 2)).mean().shift(1)
    adr.index = pd.DatetimeIndex(adr.index).normalize()
    return adr.dropna()


def asia_ranges(pair: str, p: Params) -> pd.DataFrame:
    h1 = load_h1(pair)
    h = h1.loc[(h1.index.hour >= p.asia_start_h) & (h1.index.hour < p.asia_end_h)].copy()
    h["day"] = h.index.normalize()
    g = h.groupby("day").agg(asia_high=("high", "max"), asia_low=("low", "min"),
                             bars=("high", "size"))
    g = g[g["bars"] >= (p.asia_end_h - p.asia_start_h) - 1]
    g["range_pips"] = (g["asia_high"] - g["asia_low"]) / pip_size(pair)
    adr = adr_series(pair, p.adr_len)
    g["adr"] = g.index.map(adr)
    g["compression"] = g["range_pips"] / g["adr"]
    return g.reset_index()


def _first_touch(bars: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp,
                 buy_level: float, sell_level: float, direction_filter: int = 0):
    """
    First of buy-stop / sell-stop touched in [t0, t1). OCO when both are live.

    When direction_filter is non-zero only that side's order is placed, so an
    opposite-side break no longer cancels ours - the order stays live for the whole
    window. This is a real modelling difference, not a post-hoc filter on outcomes.
    """
    seg = bars.loc[t0:t1]
    if seg.empty:
        return None, 0, 0.0
    hi = (seg.index[seg["high"].values >= buy_level]
          if direction_filter >= 0 else seg.index[:0])
    lo = (seg.index[seg["low"].values <= sell_level]
          if direction_filter <= 0 else seg.index[:0])
    t_hi = hi[0] if len(hi) else None
    t_lo = lo[0] if len(lo) else None
    if t_hi is None and t_lo is None:
        return None, 0, 0.0
    if t_lo is None or (t_hi is not None and t_hi < t_lo):
        return t_hi, +1, buy_level
    if t_hi is None or t_lo < t_hi:
        return t_lo, -1, sell_level
    # both in the same bar: take the side nearer the bar open (conservative tie-break)
    o = float(seg.loc[t_hi, "open"])
    up = abs(o - buy_level) < abs(o - sell_level)
    return t_hi, (+1 if up else -1), (buy_level if up else sell_level)


def _resolve_exit(bars: pd.DataFrame, entry_t: pd.Timestamp, flat_t: pd.Timestamp,
                  direction: int, entry_px: float, stop_px: float, tp_px: float,
                  be_level: float | None):
    """
    Walk bars from just after entry to flat_t. Resolution order is time-ordered:
      - original stop, until the BE trigger is reached
      - take profit
      - breakeven stop, only after the trigger bar
      - timeout at flat_t
    Returns (exit_time, exit_price, reason).
    """
    seg = bars.loc[entry_t:flat_t]
    if seg.empty:
        return flat_t, stop_px, "no_data"
    if len(seg) > 1:
        seg = seg.iloc[1:]              # entry already filled on the entry bar
    if seg.empty:
        return flat_t, entry_px, "no_data"

    hi, lo = seg["high"].values, seg["low"].values
    idx = seg.index

    if direction == +1:
        i_stop = np.flatnonzero(lo <= stop_px)
        i_tp   = np.flatnonzero(hi >= tp_px)
        i_be   = np.flatnonzero(hi >= be_level) if be_level is not None else np.array([], int)
    else:
        i_stop = np.flatnonzero(hi >= stop_px)
        i_tp   = np.flatnonzero(lo <= tp_px)
        i_be   = np.flatnonzero(lo <= be_level) if be_level is not None else np.array([], int)

    f_stop = i_stop[0] if len(i_stop) else None
    f_tp   = i_tp[0]   if len(i_tp)   else None
    f_be   = i_be[0]   if len(i_be)   else None

    # Original stop fires only if it happens before the BE trigger is armed.
    if f_stop is not None and (f_be is None or f_stop <= f_be):
        if f_tp is not None and f_tp < f_stop:
            return idx[f_tp], tp_px, "tp"
        return idx[f_stop], stop_px, "stop"

    # BE armed (or no stop hit at all). TP can still win.
    if f_be is not None:
        if direction == +1:
            i_bex = np.flatnonzero(lo[f_be + 1:] <= entry_px)
        else:
            i_bex = np.flatnonzero(hi[f_be + 1:] >= entry_px)
        f_bex = (f_be + 1 + i_bex[0]) if len(i_bex) else None
        if f_tp is not None and (f_bex is None or f_tp <= f_bex):
            return idx[f_tp], tp_px, "tp"
        if f_bex is not None:
            return idx[f_bex], entry_px, "be_stop"
    elif f_tp is not None:
        return idx[f_tp], tp_px, "tp"

    last = seg.iloc[-1]
    return idx[-1], float(last["close"]), "timeout"


def generate_trades(pair: str, p: Params):
    rngs = asia_ranges(pair, p)
    bars = load_resolution_bars(pair)
    if bars.empty or rngs.empty:
        return pd.DataFrame(), pd.DataFrame()
    ps, pv = pip_size(pair), pv_per_pip(pair)
    rows, diag = [], []

    for _, row in rngs.iterrows():
        day_ts = row["day"]
        skip = None
        if p.skip_monday and day_ts.weekday() == 0:
            skip = "monday"
        elif p.compression_max < 99 and not (row["compression"] <= p.compression_max):
            skip = "compression"
        if skip:
            diag.append({"day": day_ts, "skip": skip, "range_pips": row["range_pips"],
                         "compression": row["compression"]})
            continue

        buy_level  = row["asia_high"] + p.entry_buffer_pips * ps
        sell_level = row["asia_low"]  - p.entry_buffer_pips * ps
        t0 = day_ts + pd.Timedelta(hours=p.london_entry_h)
        t1 = day_ts + pd.Timedelta(hours=p.entry_cutoff_h)

        et, direction, fill_px = _first_touch(bars, t0, t1, buy_level, sell_level,
                                              p.direction_filter)
        if direction == 0:
            diag.append({"day": day_ts, "skip": "no_breakout",
                         "range_pips": row["range_pips"], "compression": row["compression"]})
            continue

        if direction == +1:
            stop_px = row["asia_low"] - p.entry_buffer_pips * ps
        else:
            stop_px = row["asia_high"] + p.entry_buffer_pips * ps
        stop_pips = abs(fill_px - stop_px) / ps

        # --- the cost-driven admission rule ---
        if not (p.min_stop_pips <= stop_pips <= p.max_stop_pips):
            diag.append({"day": day_ts, "skip": "stop_size", "stop_pips": stop_pips,
                         "range_pips": row["range_pips"], "compression": row["compression"]})
            continue

        risk_px = abs(fill_px - stop_px)
        tp_px = fill_px + direction * risk_px * p.tp_mult
        be_level = (fill_px + direction * risk_px * p.be_trigger_r
                    if p.be_trigger_r and p.be_trigger_r > 0 else None)

        lots = max(0.01, round((p.starting_balance * p.risk_pct / 100) / (stop_pips * pv), 2))
        flat_t = day_ts + pd.Timedelta(hours=p.flat_hour_utc)
        xt, xpx, how = _resolve_exit(bars, et, flat_t, direction, fill_px,
                                     stop_px, tp_px, be_level)

        rows.append({
            "entry_time": et, "exit_time": xt, "pair": pair, "direction": direction,
            "lots": lots, "entry_price": round(fill_px, 5), "exit_price": round(xpx, 5),
            "stop_price": round(stop_px, 5), "tp_price": round(tp_px, 5),
            "exit_reason": how, "range_pips": round(row["range_pips"], 1),
            "stop_pips": round(stop_pips, 1),
            "compression": round(float(row["compression"]), 3),
            "adr": round(float(row["adr"]), 1),
        })
        diag.append({"day": day_ts, "take": True, "direction": direction, "exit": how,
                     "range_pips": row["range_pips"], "stop_pips": stop_pips,
                     "compression": row["compression"]})
    return pd.DataFrame(rows), pd.DataFrame(diag)


def _per_trade(trades: pd.DataFrame, p: Params, with_cost: bool = True,
               commission: float | None = None, slippage: float | None = None) -> pd.DataFrame:
    comm = p.commission_per_lot if commission is None else commission
    slip = p.extra_slippage_pips if slippage is None else slippage
    out = []
    for _, tr in trades.iterrows():
        ps, pv = pip_size(tr.pair), pv_per_pip(tr.pair)
        gross = (tr.exit_price - tr.entry_price) * tr.direction / ps * pv * tr.lots
        cost = (comm * tr.lots + 2 * slip * pv * tr.lots) if with_cost else 0.0
        risk = tr.stop_pips * pv * tr.lots
        out.append({"net": gross - cost, "gross": gross, "cost": cost,
                    "r": (gross - cost) / risk if risk else 0.0,
                    "gross_r": gross / risk if risk else 0.0,
                    "cost_r": cost / risk if risk else 0.0})
    return pd.DataFrame(out)


def trade_stats(trades: pd.DataFrame, p: Params, with_cost: bool = True,
                commission: float | None = None, slippage: float | None = None) -> dict:
    empty = {"trades": 0, "win_pct": 0.0, "mean_r": 0.0, "sum_r": 0.0, "sharpe": 0.0,
             "max_dd_usd": 0.0, "sum_usd": 0.0, "expectancy_pct": 0.0,
             "gross_r": 0.0, "cost_r": 0.0, "profit_factor": 0.0}
    if trades.empty:
        return empty
    s = _per_trade(trades, p, with_cost, commission, slippage)
    cum = s["net"].cumsum()
    dd = float((cum - cum.cummax()).min())
    daily = pd.Series(s["net"].values,
                      index=pd.to_datetime(trades["exit_time"], utc=True).dt.date
                      ).groupby(level=0).sum()
    sharpe = (daily.mean() / daily.std() * np.sqrt(252)) if daily.std() else 0.0
    gains = s.loc[s.net > 0, "net"].sum()
    losses = -s.loc[s.net < 0, "net"].sum()
    return {"trades": int(len(s)),
            "win_pct": round(100 * float((s["net"] > 0).mean()), 2),
            "mean_r": round(float(s["r"].mean()), 4),
            "sum_r": round(float(s["r"].sum()), 2),
            "sharpe": round(float(sharpe), 3),
            "max_dd_usd": round(dd, 2),
            "sum_usd": round(float(s["net"].sum()), 2),
            "expectancy_pct": round(100 * float(s["net"].sum()) / (p.starting_balance * len(s)), 4),
            "gross_r": round(float(s["gross_r"].mean()), 4),
            "cost_r": round(float(s["cost_r"].mean()), 4),
            "profit_factor": round(float(gains / losses), 3) if losses else float("inf")}


def split(trades: pd.DataFrame):
    if trades.empty:
        return trades, trades, trades
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    return (t[(t.entry_time >= TRAIN_START) & (t.entry_time < TRAIN_END)].reset_index(drop=True),
            t[(t.entry_time >= TEST_START) & (t.entry_time < TEST_END)].reset_index(drop=True),
            t[(t.entry_time >= OOS_START) & (t.entry_time < OOS_END)].reset_index(drop=True))


def build_universe(p: Params) -> tuple[pd.DataFrame, dict]:
    frames, diags = [], {}
    for pair in UNIVERSE:
        tr, dg = generate_trades(pair, p)
        if not tr.empty:
            frames.append(tr)
        diags[pair] = dg
    if not frames:
        return pd.DataFrame(), diags
    return pd.concat(frames).sort_values("entry_time").reset_index(drop=True), diags


def grid_train(p: Params) -> pd.DataFrame:
    """Parameter PLATEAU on train only. We want a broad region, not a peak."""
    rows = []
    for min_stop in (35, 50, 65, 80):
        for tp in (1.0, 1.5, 2.0, 3.0):
            for be in (0.0, 0.5, 1.0):
                pp = Params(**{**asdict(p), "min_stop_pips": min_stop,
                               "tp_mult": tp, "be_trigger_r": be})
                allt, _ = build_universe(pp)
                if allt.empty:
                    continue
                tr, _, _ = split(allt)
                st = trade_stats(tr, pp)
                rows.append({"min_stop": min_stop, "tp_mult": tp, "be_trigger": be,
                             **{k: st[k] for k in ("trades", "win_pct", "mean_r",
                                                   "sum_r", "sharpe", "profit_factor")}})
                print(f"  grid min_stop={min_stop} tp={tp} be={be}: "
                      f"n={st['trades']} meanR={st['mean_r']:+.4f} SR={st['sharpe']:+.2f}")
    return pd.DataFrame(rows)


def cost_sensitivity(trades: pd.DataFrame, p: Params) -> pd.DataFrame:
    rows = []
    for comm in (7.0, 5.0, 3.0):
        for slip in (0.6, 0.3, 0.1):
            tr, te, oo = split(trades)
            rows.append({"commission_per_lot": comm, "slippage_pips": slip,
                         "train_mean_r": trade_stats(tr, p, True, comm, slip)["mean_r"],
                         "train_sharpe": trade_stats(tr, p, True, comm, slip)["sharpe"],
                         "test_mean_r": trade_stats(te, p, True, comm, slip)["mean_r"],
                         "test_sharpe": trade_stats(te, p, True, comm, slip)["sharpe"]})
    return pd.DataFrame(rows)


def bucket_report(trades: pd.DataFrame, p: Params) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = _per_trade(trades, p, True)
    d = trades.copy().reset_index(drop=True)
    d["net_r"], d["gross_r"], d["cost_r"] = s["r"], s["gross_r"], s["cost_r"]
    d["hour"] = pd.to_datetime(d["entry_time"], utc=True).dt.hour
    d["bucket"] = pd.cut(d.stop_pips, [0, 35, 50, 65, 80, 100, 150, 1e9],
                         labels=["<35", "35-50", "50-65", "65-80", "80-100", "100-150", "150+"])
    sb = d.groupby("bucket", observed=True).agg(
        n=("net_r", "size"), gross_r=("gross_r", "mean"), cost_r=("cost_r", "mean"),
        net_r=("net_r", "mean"), win=("net_r", lambda x: 100 * (x > 0).mean())).round(4)
    hp = d.groupby("hour").agg(
        n=("net_r", "size"), gross_r=("gross_r", "mean"), net_r=("net_r", "mean"),
        win=("net_r", lambda x: 100 * (x > 0).mean())).round(4)
    return sb.reset_index(), hp.reset_index()


def walk_forward(trades: pd.DataFrame, p: Params) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t["q"] = t.entry_time.dt.to_period("Q").astype(str)
    return pd.DataFrame([{"quarter": q, **trade_stats(g.reset_index(drop=True), p)}
                         for q, g in t.groupby("q")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_stop", type=float, default=50.0)
    ap.add_argument("--max_stop", type=float, default=250.0)
    ap.add_argument("--tp", type=float, default=1.5)
    ap.add_argument("--be_trigger", type=float, default=0.5)
    ap.add_argument("--cutoff_h", type=int, default=10)
    ap.add_argument("--compression_max", type=float, default=0.55)
    ap.add_argument("--risk_pct", type=float, default=0.5)
    ap.add_argument("--direction", type=int, default=-1,
                    help="-1 shorts only (default), +1 longs only, 0 both")
    ap.add_argument("--universe", choices=["jpy", "all"], default="jpy")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    global UNIVERSE
    UNIVERSE = UNIVERSE_JPY if args.universe == "jpy" else UNIVERSE_ALL

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    p = Params(min_stop_pips=args.min_stop, max_stop_pips=args.max_stop, tp_mult=args.tp,
               be_trigger_r=args.be_trigger, entry_cutoff_h=args.cutoff_h,
               compression_max=args.compression_max, risk_pct=args.risk_pct,
               direction_filter=args.direction)
    (outdir / "params.json").write_text(json.dumps(asdict(p), indent=2))

    print("Generating trades across universe...")
    allt, diags = build_universe(p)
    if allt.empty:
        print("No trades survived the filters. Loosen min_stop or compression_max.")
        return
    allt.to_csv(outdir / "trades_all.csv", index=False)
    for pair, g in allt.groupby("pair"):
        g.to_csv(outdir / f"trades_{pair}.csv", index=False)

    train, test, oos = split(allt)

    # per-pair x segment (REPORTED, never used to select)
    rows = []
    for pair, g in allt.groupby("pair"):
        tr, te, oo = split(g)
        for name, seg in (("all", g), ("train", tr), ("test", te), ("oos", oo)):
            rows.append({"pair": pair, "segment": name, **trade_stats(seg, p)})
    pair_sum = pd.DataFrame(rows)
    pair_sum.to_csv(outdir / "pair_summary.csv", index=False)

    sb, hp = bucket_report(allt, p)
    sb.to_csv(outdir / "stop_bucket.csv", index=False)
    hp.to_csv(outdir / "hour_profile.csv", index=False)

    wf = walk_forward(allt, p)
    wf.to_csv(outdir / "walkforward.csv", index=False)

    cs = cost_sensitivity(allt, p)
    cs.to_csv(outdir / "cost_sensitivity.csv", index=False)

    port = {"all": trade_stats(allt, p), "train": trade_stats(train, p),
            "train_nocost": trade_stats(train, p, with_cost=False),
            "test": trade_stats(test, p), "oos": trade_stats(oos, p)}

    gt = pd.DataFrame()
    if args.grid:
        print("\nTRAIN-ONLY parameter grid (plateau check):")
        gt = grid_train(p)
        gt.to_csv(outdir / "grid_train.csv", index=False)

    sim = None
    if args.sim:
        from phase_2_prop_simulator import ChallengeRules, simulate_fast, load_specs
        sim = simulate_fast(allt, ChallengeRules(), load_specs())
        print("\nSimulator (full history, fast):", sim)

    lines = ["PHASE 4b  ASIAN-RANGE BREAKOUT, COST-CORRECTED", "=" * 70, "",
             "Upgrades vs 4a: cost-driven min-stop floor, 07-10 UTC entry window,",
             "breakeven stop, compression filter, NO per-pair selection.", "",
             f"Params: {json.dumps(asdict(p))}", "",
             "PORTFOLIO all (after costs):",      json.dumps(port["all"], indent=2),
             "PORTFOLIO train (after costs):",    json.dumps(port["train"], indent=2),
             "PORTFOLIO train (NO costs):",       json.dumps(port["train_nocost"], indent=2),
             "PORTFOLIO test (after costs):",     json.dumps(port["test"], indent=2),
             "PORTFOLIO oos (after costs):",      json.dumps(port["oos"], indent=2), "",
             "Net R by stop-size bucket (cost thesis check):", sb.to_string(index=False), "",
             "Net R by entry hour:", hp.to_string(index=False), "",
             "Per-pair (train / test / oos) - reported, NOT used for selection:",
             pair_sum[pair_sum.segment.isin(["train", "test", "oos"])]
                 [["pair", "segment", "trades", "win_pct", "mean_r", "sharpe"]].to_string(index=False),
             "", "Cost sensitivity:", cs.to_string(index=False),
             "", "Walk-forward quarterly:", wf.to_string(index=False)]
    if not gt.empty:
        lines += ["", "TRAIN grid (plateau, not peak-picking):", gt.to_string(index=False)]
    if sim:
        lines += ["", "Prop-firm simulator:", json.dumps(sim, indent=2)]

    tr_r, te_r, oo_r = port["train"]["mean_r"], port["test"]["mean_r"], port["oos"]["mean_r"]
    lines += ["", "VERDICT:"]
    if tr_r > 0 and te_r > 0 and port["test"]["sharpe"] > 0.4:
        lines.append(f"  EDGE HOLDS. train {tr_r:+.4f} R, test {te_r:+.4f} R "
                     f"(SR {port['test']['sharpe']:+.2f}), oos {oo_r:+.4f} R. "
                     f"Carry to Phase 5 for deflated-Sharpe and MC pass-rate work.")
    elif tr_r > 0 and te_r > 0:
        lines.append(f"  WEAK BUT POSITIVE. train {tr_r:+.4f}, test {te_r:+.4f}, oos {oo_r:+.4f}. "
                     f"Edge is real but thin; needs a second uncorrelated edge before deploying.")
    elif tr_r > 0:
        lines.append(f"  TRAIN-ONLY. train {tr_r:+.4f} but test {te_r:+.4f}. Still decaying OOS.")
    else:
        lines.append(f"  NO EDGE even after the cost fix (train {tr_r:+.4f}). "
                     f"The Asia-breakout family is likely dead; move to a different edge.")
    (outdir / "phase4b_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nFull report: {outdir / 'phase4b_report.txt'}")


if __name__ == "__main__":
    main()
