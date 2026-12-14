"""Phase 4a - Asian-range breakout at the London open.

Hypothesis (from Phase 3 findings):
    1. Asia session (00:00-07:00 UTC) is low-vol consolidation.
    2. London open (07:00 UTC) often breaks that range in a persistent direction.
    3. Overlap (12:00-16:00 UTC) carries the follow-through.
    4. Rollover (>= 21:00 UTC) is a liquidity trap.

Rule set (strict, no in-sample tuning on test set):
    - For each trading day D (Mon-Fri):
        * Asia_high = max(high) over H1 bars [00:00, 07:00) UTC
        * Asia_low  = min(low)  over H1 bars [00:00, 07:00) UTC
        * range_pips = (Asia_high - Asia_low) / pip_size
        * Skip the day if range < MIN_RANGE_PIPS or > MAX_RANGE_PIPS (regime filter)
        * Skip Mondays (poor Asia range: the "Asia" window includes Sunday open gap).
    - At 07:00 UTC place:
        * buy-stop  at Asia_high + ENTRY_BUFFER_PIPS
        * sell-stop at Asia_low  - ENTRY_BUFFER_PIPS
      First touched wins; the other is cancelled. OCO.
    - Stop loss = opposite side of the range (symmetric width).
    - Take profit = ENTRY +/- range * TP_MULT (1R gives ~1:1 before buffers).
    - Hard timeout at 20:00 UTC flat; never carry through rollover.
    - Risk = RISK_PCT of starting balance per trade, sized off the stop distance.

Validation:
    - Train window: 2021-10-31 .. 2024-10-31  (first 3y of H1)
    - Test window : 2024-11-01 .. 2026-10-31  (last 2y, untouched when picking params)
    - Also report WALK-FORWARD by calendar quarter: no re-fit, just segment stability check.
    - Variants: TP_MULT in {1.0, 1.5, 2.0}. ENTRY_BUFFER in {0, 2, 5} pips.
      These are *reported*, not *selected*; final pick is pre-registered as (TP=1.5, buf=2).

Universe (Phase 1 cost-filtered):
    EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF  (6 cheapest majors)
    + AUDJPY, EURJPY, GBPJPY (JPY crosses; big ranges but 1.3-1.5 pip spread => fine)

Outputs (output/phase4_asia_breakout/):
    trades_<PAIR>.csv              per-trade blotter in simulator schema
    trades_all.csv                 concatenated across pairs
    per_day_<PAIR>.csv             per-day diagnostic (range, side, result, R-multiple)
    pair_summary.csv               trades, win %, expectancy, Sharpe, max DD per pair
    variant_grid.csv               TP x buffer grid results (train only)
    walkforward.csv                per-quarter stats, both train and test
    phase4a_report.txt             findings + a go/no-go on this edge

Usage:
    python phase_4_asia_breakout.py
    python phase_4_asia_breakout.py --tp 1.5 --buffer 2 --risk_pct 0.5 --min_range 15 --max_range 120
    python phase_4_asia_breakout.py --sim      # also run the Phase-2 simulator on the trade list
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "phase4_asia_breakout"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")

UNIVERSE = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF",
            "AUDJPY", "EURJPY", "GBPJPY"]

# 60/20/20 train/test/out-of-sample over 5y of H1. OOS held back for Phase 5 only.
TRAIN_START = pd.Timestamp("2021-10-31", tz="UTC")
TRAIN_END   = pd.Timestamp("2024-10-31", tz="UTC")   # 3y train
TEST_START  = pd.Timestamp("2024-11-01", tz="UTC")
TEST_END    = pd.Timestamp("2026-04-30", tz="UTC")   # 1.5y test
OOS_START   = pd.Timestamp("2026-05-01", tz="UTC")
OOS_END     = pd.Timestamp("2026-10-31", tz="UTC")   # 0.5y OOS - DO NOT PEEK


@dataclass
class Params:
    tp_mult: float = 1.5
    entry_buffer_pips: float = 2.0
    min_range_pips: float = 15.0
    max_range_pips: float = 150.0
    asia_start_h: int = 0
    asia_end_h: int = 7            # exclusive (so bars 00..06)
    london_entry_h: int = 7
    flat_hour_utc: int = 20
    skip_monday: bool = True
    risk_pct: float = 0.5
    starting_balance: float = 100_000.0
    commission_per_lot: float = 7.0
    extra_slippage_pips: float = 0.3


def pip_size(pair: str) -> float:
    return SPECS.loc[pair, "point"] * 10.0


def pv_per_pip(pair: str) -> float:
    return SPECS.loc[pair, "trade_tick_value"] * 10.0


@lru_cache(maxsize=32)
def load_h1(pair: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "H1" / f"{pair}_H1.csv", index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df


@lru_cache(maxsize=32)
def load_m1(pair: str) -> pd.DataFrame:
    f = DATA / "M1" / f"{pair}_M1.csv"
    if not f.exists(): return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df


@lru_cache(maxsize=32)
def load_m15(pair: str) -> pd.DataFrame:
    f = DATA / "M15" / f"{pair}_M15.csv"
    if not f.exists(): return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df


def load_resolution_bars(pair: str) -> pd.DataFrame:
    """
    Prefer M1 where it exists (last ~1y, most accurate), fall back to M15 (3y), then H1 (5y).
    We stitch: use the finest resolution available for each date range.
    """
    m1 = load_m1(pair)
    m15 = load_m15(pair)
    h1 = load_h1(pair)
    frames = []
    if not h1.empty:
        cutoff = m15.index.min() if not m15.empty else pd.Timestamp.max.tz_localize("UTC")
        frames.append(h1.loc[:cutoff - pd.Timedelta(hours=1)])
    if not m15.empty:
        cutoff = m1.index.min() if not m1.empty else pd.Timestamp.max.tz_localize("UTC")
        frames.append(m15.loc[(m15.index >= (h1.index.min() if frames else m15.index.min()))
                              & (m15.index < cutoff)])
    if not m1.empty:
        frames.append(m1)
    bars = pd.concat([f for f in frames if not f.empty]).sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    return bars[["open", "high", "low", "close"]]


def asia_ranges(pair: str, p: Params) -> pd.DataFrame:
    """Per trading day, compute Asia session high/low from H1."""
    h1 = load_h1(pair)
    h = h1.loc[(h1.index.hour >= p.asia_start_h) & (h1.index.hour < p.asia_end_h)].copy()
    h["day"] = h.index.date
    g = h.groupby("day").agg(asia_high=("high", "max"), asia_low=("low", "min"), bars=("high", "size"))
    g = g[g["bars"] >= (p.asia_end_h - p.asia_start_h) - 1]   # tolerate 1 missing bar
    g["range_pips"] = (g["asia_high"] - g["asia_low"]) / pip_size(pair)
    return g.reset_index()


def _first_touch_m1(m1: pd.DataFrame, start_t: pd.Timestamp, end_t: pd.Timestamp,
                     buy_level: float, sell_level: float,
                     ) -> tuple[pd.Timestamp | None, int, float]:
    """Walk M1 between [start, end). Return (touch_time, direction, fill_px). First touched wins."""
    seg = m1.loc[start_t:end_t]
    if seg.empty: return None, 0, 0.0
    hi_touch = seg[seg["high"] >= buy_level]
    lo_touch = seg[seg["low"]  <= sell_level]
    t_hi = hi_touch.index[0] if not hi_touch.empty else None
    t_lo = lo_touch.index[0] if not lo_touch.empty else None
    if t_hi is None and t_lo is None: return None, 0, 0.0
    if t_hi is not None and (t_lo is None or t_hi < t_lo):
        return t_hi, +1, buy_level
    if t_lo is not None and (t_hi is None or t_lo < t_hi):
        return t_lo, -1, sell_level
    # same minute (both breakouts in one bar) - go with the direction whose level is closer to the bar's open
    bar = seg.loc[t_hi]
    return t_hi, (+1 if abs(bar["open"] - buy_level) < abs(bar["open"] - sell_level) else -1), \
           (buy_level if abs(bar["open"] - buy_level) < abs(bar["open"] - sell_level) else sell_level)


def _resolve_exit(m1: pd.DataFrame, entry_t: pd.Timestamp, flat_t: pd.Timestamp,
                   direction: int, stop_px: float, tp_px: float
                   ) -> tuple[pd.Timestamp, float, str]:
    """Walk M1 from entry (exclusive) to flat_t. First of stop / TP / timeout wins."""
    seg = m1.loc[entry_t:flat_t]
    if seg.empty:
        return flat_t, stop_px, "no_data"
    if len(seg) > 1: seg = seg.iloc[1:]   # exclude the entry bar (fill already happened there)
    if direction == +1:
        stop_hits = seg[seg["low"] <= stop_px]
        tp_hits = seg[seg["high"] >= tp_px]
    else:
        stop_hits = seg[seg["high"] >= stop_px]
        tp_hits = seg[seg["low"] <= tp_px]
    first_s = stop_hits.index[0] if not stop_hits.empty else None
    first_t = tp_hits.index[0]  if not tp_hits.empty else None
    if first_s is None and first_t is None:
        last = seg.iloc[-1]
        return seg.index[-1], float(last["close"]), "timeout"
    if first_s is not None and (first_t is None or first_s <= first_t):
        return first_s, stop_px, "stop"
    return first_t, tp_px, "tp"


def generate_trades(pair: str, p: Params) -> pd.DataFrame:
    rngs = asia_ranges(pair, p)
    m1 = load_resolution_bars(pair)        # stitched M1 -> M15 -> H1 for full 5y
    if m1.empty: return pd.DataFrame()
    ps = pip_size(pair)
    pv = pv_per_pip(pair)
    rows, diag = [], []

    for _, row in rngs.iterrows():
        day = row["day"]
        day_ts = pd.Timestamp(day).tz_localize("UTC")
        if p.skip_monday and day_ts.weekday() == 0:
            diag.append({"day": day, "skip": "monday"}); continue
        if row["range_pips"] < p.min_range_pips or row["range_pips"] > p.max_range_pips:
            diag.append({"day": day, "skip": "range_filter", "range_pips": row["range_pips"]}); continue

        entry_window_start = day_ts + pd.Timedelta(hours=p.london_entry_h)
        entry_window_end   = day_ts + pd.Timedelta(hours=p.flat_hour_utc)
        buy_level  = row["asia_high"] + p.entry_buffer_pips * ps
        sell_level = row["asia_low"]  - p.entry_buffer_pips * ps

        et, direction, fill_px = _first_touch_m1(m1, entry_window_start, entry_window_end,
                                                 buy_level, sell_level)
        if direction == 0:
            diag.append({"day": day, "skip": "no_breakout", "range_pips": row["range_pips"]}); continue

        # SL at opposite side of the range + buffer; TP = range * tp_mult
        if direction == +1:
            stop_px = row["asia_low"]  - p.entry_buffer_pips * ps
            tp_px   = fill_px + (fill_px - stop_px) * p.tp_mult / 1.0  # 1R = range + 2*buf
        else:
            stop_px = row["asia_high"] + p.entry_buffer_pips * ps
            tp_px   = fill_px - (stop_px - fill_px) * p.tp_mult / 1.0

        stop_pips = abs(fill_px - stop_px) / ps
        if stop_pips <= 0:
            diag.append({"day": day, "skip": "degenerate_stop"}); continue
        lots = max(0.01, round((p.starting_balance * p.risk_pct / 100) / (stop_pips * pv), 2))

        flat_t = day_ts + pd.Timedelta(hours=p.flat_hour_utc)
        xt, xpx, how = _resolve_exit(m1, et, flat_t, direction, stop_px, tp_px)

        rows.append({
            "entry_time": et, "exit_time": xt, "pair": pair, "direction": direction, "lots": lots,
            "entry_price": round(fill_px, 5), "exit_price": round(xpx, 5),
            "stop_price": round(stop_px, 5),  "tp_price": round(tp_px, 5),
            "exit_reason": how, "range_pips": round(row["range_pips"], 1),
            "stop_pips": round(stop_pips, 1),
        })
        diag.append({"day": day, "take": True, "direction": direction, "exit": how,
                     "range_pips": row["range_pips"], "stop_pips": stop_pips})
    return pd.DataFrame(rows), pd.DataFrame(diag)


def trade_stats(trades: pd.DataFrame, p: Params, with_cost: bool = True) -> dict:
    if trades.empty:
        return {"trades": 0, "wins": 0, "win_pct": 0.0, "sum_r": 0.0, "mean_r": 0.0,
                "sharpe": 0.0, "max_dd_r": 0.0, "expectancy_pct": 0.0}
    # R multiple: profit / (stop_pips * pv_per_pip * lots) in USD, divided by the dollar risk
    rows = []
    for _, tr in trades.iterrows():
        ps = pip_size(tr.pair)
        pv = pv_per_pip(tr.pair)
        gross = (tr.exit_price - tr.entry_price) * tr.direction / ps * pv * tr.lots
        cost = 0.0
        if with_cost:
            cost = p.commission_per_lot * tr.lots + 2 * p.extra_slippage_pips * pv * tr.lots
        net = gross - cost
        risk = tr.stop_pips * pv * tr.lots
        rows.append({"net": net, "r": net / risk if risk else 0.0, "risk_usd": risk})
    s = pd.DataFrame(rows)
    cum = s["net"].cumsum()
    dd = (cum - cum.cummax()).min()
    daily_pnl = pd.Series(s["net"].values, index=trades["exit_time"].dt.date).groupby(level=0).sum()
    sharpe = (daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)) if daily_pnl.std() else 0.0
    return {"trades": int(len(s)),
            "wins": int((s["net"] > 0).sum()),
            "win_pct": round(100 * (s["net"] > 0).mean(), 2),
            "sum_usd": round(float(s["net"].sum()), 2),
            "mean_r": round(float(s["r"].mean()), 3),
            "sum_r": round(float(s["r"].sum()), 2),
            "sharpe": round(float(sharpe), 3),
            "max_dd_usd": round(float(dd), 2),
            "expectancy_pct": round(100 * s["net"].sum() / (p.starting_balance * len(s)) if len(s) else 0, 4)}


def split_train_test(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if trades.empty: return trades, trades, trades
    tr = trades.copy()
    tr["entry_time"] = pd.to_datetime(tr["entry_time"], utc=True)
    train = tr[(tr.entry_time >= TRAIN_START) & (tr.entry_time < TRAIN_END)]
    test  = tr[(tr.entry_time >= TEST_START) & (tr.entry_time < TEST_END)]
    oos   = tr[(tr.entry_time >= OOS_START) & (tr.entry_time < OOS_END)]
    return train.reset_index(drop=True), test.reset_index(drop=True), oos.reset_index(drop=True)


def walk_forward(trades: pd.DataFrame, p: Params) -> pd.DataFrame:
    if trades.empty: return pd.DataFrame()
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t["q"] = t.entry_time.dt.to_period("Q").astype(str)
    rows = []
    for q, g in t.groupby("q"):
        s = trade_stats(g.reset_index(drop=True), p, with_cost=True)
        rows.append({"quarter": q, **s})
    return pd.DataFrame(rows)


def variant_grid(pair_frames: dict[str, pd.DataFrame], p: Params,
                 tp_grid=(1.0, 1.5, 2.0), buf_grid=(0, 2, 5)) -> pd.DataFrame:
    """We regenerate trades at each (TP, buffer) combo. Train window only."""
    rows = []
    for tp in tp_grid:
        for buf in buf_grid:
            pp = Params(**{**p.__dict__, "tp_mult": tp, "entry_buffer_pips": buf})
            all_trades = []
            for pair in UNIVERSE:
                trades, _ = generate_trades(pair, pp)
                if not trades.empty: all_trades.append(trades)
            if not all_trades:
                continue
            tr = pd.concat(all_trades)
            train, _, _ = split_train_test(tr)
            s = trade_stats(train, pp, with_cost=True)
            rows.append({"tp_mult": tp, "entry_buffer": buf, **s})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=float, default=1.5)
    ap.add_argument("--buffer", type=float, default=2.0)
    ap.add_argument("--risk_pct", type=float, default=0.5)
    ap.add_argument("--min_range", type=float, default=15.0)
    ap.add_argument("--max_range", type=float, default=150.0)
    ap.add_argument("--grid", action="store_true", help="scan TP x buffer on train set")
    ap.add_argument("--sim", action="store_true", help="also run Phase-2 simulator on resulting trade list")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    p = Params(tp_mult=args.tp, entry_buffer_pips=args.buffer, risk_pct=args.risk_pct,
               min_range_pips=args.min_range, max_range_pips=args.max_range)
    (outdir / "params.json").write_text(json.dumps(p.__dict__, indent=2))

    # per-pair generation
    all_trades, per_pair = [], []
    for pair in UNIVERSE:
        trades, diag = generate_trades(pair, p)
        if trades.empty:
            print(f"[{pair}] no trades"); continue
        trades.to_csv(outdir / f"trades_{pair}.csv", index=False)
        diag.to_csv(outdir / f"per_day_{pair}.csv", index=False)
        all_trades.append(trades)
        train, test, oos = split_train_test(trades)
        per_pair.append({"pair": pair,
                         "all": trade_stats(trades, p),
                         "train": trade_stats(train, p),
                         "test": trade_stats(test, p),
                         "oos": trade_stats(oos, p)})
    if not all_trades:
        print("No trades anywhere."); return
    all_df = pd.concat(all_trades).sort_values("entry_time").reset_index(drop=True)
    all_df.to_csv(outdir / "trades_all.csv", index=False)

    # Flatten pair_summary
    rows = []
    for pp in per_pair:
        for seg in ("all", "train", "test", "oos"):
            rows.append({"pair": pp["pair"], "segment": seg, **pp[seg]})
    pd.DataFrame(rows).to_csv(outdir / "pair_summary.csv", index=False)

    # Portfolio stats
    train_df, test_df, oos_df = split_train_test(all_df)
    port_all   = trade_stats(all_df, p)
    port_train = trade_stats(train_df, p)
    port_test  = trade_stats(test_df, p)
    port_oos   = trade_stats(oos_df, p)
    port_noc_tr = trade_stats(train_df, p, with_cost=False)

    # Walk forward (quarterly, no refit)
    wf = walk_forward(all_df, p)
    wf.to_csv(outdir / "walkforward.csv", index=False)

    # Variant grid
    if args.grid:
        vg = variant_grid({p_: None for p_ in UNIVERSE}, p)
        vg.to_csv(outdir / "variant_grid.csv", index=False)
        print("\nVariant grid (train):\n", vg.to_string(index=False))

    # Simulator pass check
    sim_summary = None
    if args.sim:
        from phase_2_prop_simulator import ChallengeRules, simulate_fast, load_specs
        rules = ChallengeRules()
        s = simulate_fast(all_df, rules, load_specs())
        sim_summary = s
        print("\nSimulator (full history, fast):", s)

    # ---- Report ----
    lines = ["PHASE 4a  ASIAN-RANGE BREAKOUT", "=" * 60, "",
             f"Params: TP mult = {p.tp_mult}  buffer = {p.entry_buffer_pips} pips  "
             f"range filter {p.min_range_pips}-{p.max_range_pips} pips  risk {p.risk_pct}%",
             f"Universe: {', '.join(UNIVERSE)}  (n={len(UNIVERSE)})",
             f"Train: {TRAIN_START.date()}..{TRAIN_END.date()}   Test: {TEST_START.date()}..{TEST_END.date()}",
             "",
             "PORTFOLIO (all trades, after costs):", json.dumps(port_all, indent=2),
             "PORTFOLIO train (3y, after costs):",   json.dumps(port_train, indent=2),
             "PORTFOLIO train (NO costs):",          json.dumps(port_noc_tr, indent=2),
             "PORTFOLIO test (1.5y, after costs):",  json.dumps(port_test, indent=2),
             "PORTFOLIO OOS (0.5y - should be untouched for later phases):",
             json.dumps(port_oos, indent=2),
             "",
             "Per-pair summary (test segment, after costs):"]
    pps_df = pd.DataFrame(rows)
    lines.append(pps_df[pps_df.segment == "test"].to_string(index=False))
    lines += ["", "Walk-forward quarterly stats:", wf.to_string(index=False)]
    if sim_summary:
        lines += ["", "Prop-firm simulator verdict:", json.dumps(sim_summary, indent=2)]

    # Decision
    train_edge = port_train["mean_r"]
    test_edge  = port_test["mean_r"]
    lines += ["", "VERDICT:"]
    if port_train["mean_r"] > 0 and port_test["mean_r"] > 0 and port_test["sharpe"] > 0.4:
        lines.append(f"  POSITIVE edge: train mean R = {train_edge:.3f}, test mean R = {test_edge:.3f}, "
                     f"test Sharpe = {port_test['sharpe']:.2f}. Carry to Phase 5 (rigorous testing).")
    elif port_train["mean_r"] > 0 and port_test["mean_r"] <= 0:
        lines.append(f"  OVERFIT: train mean R = {train_edge:.3f} > 0 but test mean R = {test_edge:.3f} <= 0. "
                     f"The pattern decayed OOS. Try per-pair filters or regime filters, else kill.")
    elif port_train["mean_r"] <= 0:
        lines.append(f"  NO EDGE on train (mean R = {train_edge:.3f}). The straight breakout doesn't pay "
                     f"after costs. Consider: trade only overlap-session breaks, filter by prior-day trend, "
                     f"or try the opposite (fade the breakout) in low-ADR regimes.")
    else:
        lines.append(f"  MARGINAL: train R = {train_edge:.3f}, test R = {test_edge:.3f}. Not worth deploying.")
    (outdir / "phase4a_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nFull report: {outdir / 'phase4a_report.txt'}")


if __name__ == "__main__":
    main()
