"""Phase 8 - Fixed stop-loss x reward:risk grid.

QUESTION
--------
If the stop is pinned at a fixed pip distance (10, 20, 50 ...) and the take profit
is a fixed multiple of it (1:1.2, 1:1.5, 1:2, 1:2.2 ...), what win rate do we
actually get, and does it clear the win rate we NEED?

This is deliberately different from phases 4c/4d, where the stop was STRUCTURAL
(the opposite side of the Asia range) and therefore varied trade to trade. Here
the entry signal is held constant and only the exit geometry changes, so the grid
isolates the effect of stop distance and R:R.

THE ARITHMETIC THAT DOMINATES THE ANSWER
----------------------------------------
Round-turn cost is a fixed number of pips (commission + spread + slippage,
~1.9-3.6 pips on our universe). So for a stop of S pips, take profit S*rr, cost c:

    win  pays   +S*rr - c
    loss pays   -S  - c
    breakeven win rate  p* = (S + c) / (S * (1 + rr))

The c in the numerator is what kills tight stops: at S=10, c=3 the cost is 30% of
the risked distance, so p* is pushed far above the textbook 1/(1+rr). Doubling the
stop roughly halves the cost burden. The grid below reports p* beside the achieved
win rate so the gap is explicit.

ENTRY SIGNAL (held fixed, taken from the validated phase 4c)
------------------------------------------------------------
Asia range 00:00-07:00 UTC, break of the range edge between 07:00 and 10:00 UTC,
direction = the side that unwinds the positive-carry position, compression filter
asia_range <= 0.55 * ADR20, Mondays skipped. The phase-4c minimum-stop screen is
deliberately NOT applied here - admitting the tight stops is the whole point.

Exits are plain SL/TP with a hard flat at 20:00 UTC (no breakeven stop), because
the question is about fixed geometry. --be adds the breakeven stop for comparison.

Usage:
    python phase_8_fixed_sl_grid.py
    python phase_8_fixed_sl_grid.py --sl 5,10,15,20,30,50,75,100 --rr 1.0,1.2,1.5,2,2.2,2.5,3
    python phase_8_fixed_sl_grid.py --be
    python phase_8_fixed_sl_grid.py --per_pair
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phase_4c_carry_crash_breakout import (
    Params, SPECS, asia_ranges, load_bars, _first_touch, trade_direction,
    pip_size, pv_per_pip, cost_pips, eligible_universe,
    TRAIN_START, TRAIN_END, TEST_START, TEST_END, OOS_START, OOS_END,
)

ROOT = Path(__file__).parent
OUT = ROOT / "output" / "phase8_fixed_sl"


def required_win_rate(sl_pips: float, rr: float, cost: float) -> float:
    """p* such that expectancy is exactly zero, in percent."""
    denom = sl_pips * (1.0 + rr)
    if denom <= 0:
        return np.nan
    return 100.0 * (sl_pips + cost) / denom


def resolve_fixed(bars, entry_t, flat_t, direction, entry_px, stop_px, tp_px,
                  be_level=None):
    """SL / TP / timeout, optionally with a breakeven stop once be_level trades."""
    seg = bars.loc[entry_t:flat_t]
    if seg.empty:
        return flat_t, stop_px, "no_data"
    if len(seg) > 1:
        seg = seg.iloc[1:]
    if seg.empty:
        return flat_t, entry_px, "no_data"
    hi, lo, idx = seg["high"].values, seg["low"].values, seg.index
    if direction == +1:
        i_s, i_t = np.flatnonzero(lo <= stop_px), np.flatnonzero(hi >= tp_px)
        i_b = np.flatnonzero(hi >= be_level) if be_level is not None else np.array([], int)
    else:
        i_s, i_t = np.flatnonzero(hi >= stop_px), np.flatnonzero(lo <= tp_px)
        i_b = np.flatnonzero(lo <= be_level) if be_level is not None else np.array([], int)
    f_s = i_s[0] if len(i_s) else None
    f_t = i_t[0] if len(i_t) else None
    f_b = i_b[0] if len(i_b) else None
    if f_s is not None and (f_b is None or f_s <= f_b):
        if f_t is not None and f_t < f_s:
            return idx[f_t], tp_px, "tp"
        return idx[f_s], stop_px, "stop"
    if f_b is not None:
        tail = (lo[f_b + 1:] <= entry_px) if direction == +1 else (hi[f_b + 1:] >= entry_px)
        i_bx = np.flatnonzero(tail)
        f_bx = (f_b + 1 + i_bx[0]) if len(i_bx) else None
        if f_t is not None and (f_bx is None or f_t <= f_bx):
            return idx[f_t], tp_px, "tp"
        if f_bx is not None:
            return idx[f_bx], entry_px, "be_stop"
    elif f_t is not None:
        return idx[f_t], tp_px, "tp"
    return idx[-1], float(seg.iloc[-1]["close"]), "timeout"


def collect_entries(pairs, p: Params) -> pd.DataFrame:
    """Entry signals only - no stop screen. One row per breakout."""
    rows = []
    for pair in pairs:
        g = asia_ranges(pair, p)
        bars = load_bars(pair)
        if g.empty or bars.empty:
            continue
        ps = pip_size(pair)
        for _, row in g.iterrows():
            day = row["day"]
            if p.skip_monday and day.weekday() == 0:
                continue
            if not (row["compression"] <= p.compression_max):
                continue
            d_allowed = trade_direction(row["carry"], p)
            if d_allowed == 99:
                continue
            buy = row["asia_high"] + p.entry_buffer_pips * ps
            sell = row["asia_low"] - p.entry_buffer_pips * ps
            t0 = day + pd.Timedelta(hours=p.london_entry_h)
            t1 = day + pd.Timedelta(hours=p.entry_cutoff_h)
            et, direction, fill = _first_touch(bars, t0, t1, buy, sell, d_allowed)
            if direction == 0:
                continue
            rows.append({"pair": pair, "day": day, "entry_time": et,
                         "direction": direction, "entry_price": fill,
                         "flat_time": day + pd.Timedelta(hours=p.flat_hour_utc)})
    return pd.DataFrame(rows)


def run_grid(entries: pd.DataFrame, sl_list, rr_list, p: Params,
             use_be: bool, be_trigger: float) -> pd.DataFrame:
    bars_cache = {pair: load_bars(pair) for pair in entries["pair"].unique()}
    out = []
    for sl in sl_list:
        for rr in rr_list:
            recs = []
            for _, e in entries.iterrows():
                pair = e["pair"]
                ps = pip_size(pair)
                c = cost_pips(pair, p)
                bars = bars_cache[pair]
                d = e["direction"]
                entry = e["entry_price"]
                stop_px = entry - d * sl * ps
                tp_px = entry + d * sl * rr * ps
                be_lv = entry + d * sl * be_trigger * ps if use_be else None
                xt, xpx, how = resolve_fixed(bars, e["entry_time"], e["flat_time"],
                                             d, entry, stop_px, tp_px, be_lv)
                move = (xpx - entry) * d / ps
                recs.append({"pair": pair, "entry_time": e["entry_time"],
                             "net_pips": move - c, "cost": c, "how": how})
            r = pd.DataFrame(recs)
            if r.empty:
                continue
            mean_cost = r["cost"].mean()
            wins = r[r.net_pips > 0]
            losses = r[r.net_pips <= 0]
            need = required_win_rate(sl, rr, mean_cost)
            got = 100.0 * len(wins) / len(r)
            out.append({
                "sl_pips": sl, "rr": rr, "tp_pips": round(sl * rr, 1),
                "trades": len(r),
                "win_pct": round(got, 2),
                "need_win_pct": round(need, 2),
                "edge_pts": round(got - need, 2),
                "avg_win_pips": round(wins.net_pips.mean(), 1) if len(wins) else 0.0,
                "avg_loss_pips": round(losses.net_pips.mean(), 1) if len(losses) else 0.0,
                "exp_pips": round(r.net_pips.mean(), 2),
                "exp_r": round(r.net_pips.mean() / sl, 4),
                "cost_pips": round(mean_cost, 2),
                "cost_as_pct_of_sl": round(100 * mean_cost / sl, 1),
                "tp_hit_pct": round(100 * (r.how == "tp").mean(), 1),
                "stop_hit_pct": round(100 * (r.how == "stop").mean(), 1),
                "timeout_pct": round(100 * (r.how == "timeout").mean(), 1),
                "total_pips": round(r.net_pips.sum(), 0),
            })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sl", default="5,10,15,20,30,50,75,100")
    ap.add_argument("--rr", default="1.0,1.2,1.5,2.0,2.2,2.5,3.0")
    ap.add_argument("--be", action="store_true", help="add a breakeven stop at --be_trigger R")
    ap.add_argument("--be_trigger", type=float, default=0.5)
    ap.add_argument("--per_pair", action="store_true")
    ap.add_argument("--segment", choices=["all", "train", "test", "oos"], default="all")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    sl_list = [float(x) for x in args.sl.split(",")]
    rr_list = [float(x) for x in args.rr.split(",")]

    p = Params(compression_max=0.55, direction_mode="carry", entry_cutoff_h=10)
    uni = eligible_universe(Params(max_cost_r=0.06, compression_max=0.55), False)
    pairs = list(uni.loc[uni.eligible, "pair"])
    print(f"Universe ({len(pairs)}): {', '.join(pairs)}")
    print("Collecting entry signals (no minimum-stop screen)...")
    entries = collect_entries(pairs, p)
    print(f"  {len(entries)} breakout entries\n")

    if args.segment != "all":
        lo, hi = {"train": (TRAIN_START, TRAIN_END), "test": (TEST_START, TEST_END),
                  "oos": (OOS_START, OOS_END)}[args.segment]
        entries = entries[(entries.entry_time >= lo) & (entries.entry_time < hi)]
        print(f"  segment {args.segment}: {len(entries)} entries\n")

    grid = run_grid(entries, sl_list, rr_list, p, args.be, args.be_trigger)
    tag = "_be" if args.be else ""
    grid.to_csv(outdir / f"grid{tag}_{args.segment}.csv", index=False)

    pd.set_option("display.width", 250)
    print("=" * 130)
    print(f"FIXED SL x R:R GRID   (breakeven stop: {'ON' if args.be else 'off'}, "
          f"segment: {args.segment})")
    print("  win_pct      = win rate actually achieved")
    print("  need_win_pct = win rate required to break even AFTER cost")
    print("  edge_pts     = achieved minus required (positive = profitable)")
    print("=" * 130)
    cols = ["sl_pips", "rr", "tp_pips", "trades", "win_pct", "need_win_pct", "edge_pts",
            "avg_win_pips", "avg_loss_pips", "exp_pips", "exp_r",
            "cost_as_pct_of_sl", "tp_hit_pct", "stop_hit_pct", "timeout_pct", "total_pips"]
    print(grid[cols].to_string(index=False))

    print()
    print("=" * 130)
    print("PROFITABLE COMBINATIONS (edge_pts > 0), best expectancy in R first")
    print("=" * 130)
    good = grid[grid.exp_r > 0].sort_values("exp_r", ascending=False)
    print(good[cols].to_string(index=False) if len(good) else "  NONE")

    print()
    print("=" * 130)
    print("REQUIRED WIN RATE TABLE (pure arithmetic, cost = 3.0 pips)")
    print("  p* = (SL + cost) / (SL * (1 + rr))   -- what you must beat just to break even")
    print("=" * 130)
    hdr = "SL\\RR " + "".join(f"{rr:>9.2f}" for rr in rr_list) + "   | textbook (cost=0)"
    print(hdr)
    for sl in sl_list:
        line = f"{sl:>5.0f} " + "".join(
            f"{required_win_rate(sl, rr, 3.0):>8.1f}%" for rr in rr_list)
        print(line)
    print("  --- for reference, with zero cost: " +
          "".join(f"{100/(1+rr):>8.1f}%" for rr in rr_list))

    if args.per_pair:
        print()
        print("=" * 130)
        print("PER-PAIR at the best overall (SL, RR)")
        print("=" * 130)
        if len(good):
            bsl, brr = good.iloc[0].sl_pips, good.iloc[0].rr
            sub = run_grid(entries, [bsl], [brr], p, args.be, args.be_trigger)
            print(f"(SL={bsl:.0f} pips, RR=1:{brr})")
            for pair in sorted(entries.pair.unique()):
                e = entries[entries.pair == pair]
                g = run_grid(e, [bsl], [brr], p, args.be, args.be_trigger)
                if len(g):
                    r = g.iloc[0]
                    print(f"  {pair}: n={r.trades:>4}  win={r.win_pct:>5.2f}%  "
                          f"need={r.need_win_pct:>5.2f}%  exp={r.exp_pips:>+6.2f} pips  "
                          f"cost={r.cost_pips:.2f}")

    print(f"\nSaved: {outdir / f'grid{tag}_{args.segment}.csv'}")


if __name__ == "__main__":
    main()
