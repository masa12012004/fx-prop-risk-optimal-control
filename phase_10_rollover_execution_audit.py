"""Phase 10 - Rollover financing, lookahead audit, and cost attribution.

THE PAPER
---------
"Decomposable Reward Modeling and Realistic Environment Design for Reinforcement
Learning-Based Forex Trading", Nabeel Ahmad Saidd, arXiv:2604.00031v2.

Unusually honest paper. It states outright that "all evaluation metrics are
computed exclusively on training trajectories... No held-out or test split is
used at any stage" and that results are single-seed (42). So its headline
numbers - Sharpe 0.765, cumulative return 57.09% on EURUSD - are IN-SAMPLE and
carry no information about edge. There is nothing to replicate performance-wise,
and the paper does not claim otherwise.

Its value to us is entirely methodological. Three of its design contracts are
things our own backtests either ignore or have never verified, and one of them
lands directly on the upgrade I proposed last turn.

WHAT THIS FILE TESTS
--------------------
1. ROLLOVER FINANCING (the paper's Section 3.4.2: financing charged at 22:00 UTC,
   TRIPLE on Wednesdays). We have never charged this. It did not matter while
   every sleeve was flat before 20:00 UTC - but the next upgrade I proposed was
   to let 4c's carry-crash trades RUN PAST DAY ONE, and that change crosses the
   financing boundary.

   This is not a small correction, because of what 4c trades. 4c deliberately
   SHORTS the positive-carry pair - it shorts the high-yielding base currency
   against the low-yielding quote. That is the losing side of the swap by
   construction: holding it overnight means PAYING the rate differential, and
   paying it triple on Wednesday. The sleeve's own thesis guarantees it is on the
   wrong side of financing. So the multi-day hold has to clear a hurdle that the
   same-day version never faced, and this file measures that hurdle before any
   effort goes into building it.

2. ANTI-LOOKAHEAD CONTRACT (the paper's eq (2): observe close_t -> decide ->
   fill open_t+1 -> mark close_t+1). Our sleeves fill intrabar at a level, which
   is a different and generally defensible convention, but it has specific failure
   modes worth checking: a gap through the level, and a bar where both the stop
   and the target are inside the same bar's range. This audits how often our
   trades depend on intrabar path assumptions we cannot actually resolve.

3. COST ATTRIBUTION (the paper's decomposable-reward idea, applied to accounting
   rather than to a reward signal). Decompose every trade's R into gross price
   move, spread, commission, slippage and - once (1) is modelled - financing. We
   have a single lumped `cost_pips`; splitting it shows which component to attack.

4. BENCHMARK REPLICATION (the paper's Table 10). It reports that on EURUSD hourly
   2022-2025, under realistic frictions, buy-and-hold (Sharpe -0.358), momentum
   (-1.355) and mean-reversion (-0.807) all LOSE. That is an independent external
   check on our Phase 4c finding that the USD majors cannot carry their own cost.
   Worth confirming on our data since it is nearly free to run.

Usage:
    python phase_10_rollover_execution_audit.py              # all four parts
    python phase_10_rollover_execution_audit.py --part 1     # rollover only
    python phase_10_rollover_execution_audit.py --hold_days 1 2 3 5
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "phase10_rollover_audit"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")
SPREADS = pd.read_csv(ROOT / "output" / "phase1_audit" / "spread_summary.csv").set_index("pair")

TRADES_4C = [ROOT / "output" / "phase4c_final" / "trades_all.csv",
             ROOT / "output" / "phase4c_carry_crash" / "trades_all.csv"]

ROLLOVER_HOUR_UTC = 22      # paper Section 3.4.2
TRIPLE_WEEKDAY = 2          # Wednesday (Mon=0), carries Sat+Sun value dates


@dataclass
class Params:
    commission_per_lot: float = 7.0
    slippage_pips: float = 0.3
    # Broker financing is the interbank differential plus a markup the broker keeps
    # on BOTH sides. 0.5%/yr each way is typical for a retail ECN account; it is
    # the parameter most worth stressing, so it is swept below rather than trusted.
    broker_markup_pct: float = 0.50


def pip_size(pair): return SPECS.loc[pair, "point"] * 10.0
def pv_per_pip(pair): return SPECS.loc[pair, "trade_tick_value"] * 10.0


def spread_pips(pair):
    if pair in SPREADS.index:
        return float(SPREADS.loc[pair, "median_spread_pips"])
    return float(SPECS.loc[pair, "spread"]) * SPECS.loc[pair, "point"] / pip_size(pair)


def comm_pips(pair, p): return p.commission_per_lot / pv_per_pip(pair)
def cost_pips(pair, p): return comm_pips(pair, p) + spread_pips(pair) + 2 * p.slippage_pips


@lru_cache(maxsize=64)
def load_tf(pair, tf):
    f = DATA / tf / f"{pair}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df[["open", "high", "low", "close"]]


@lru_cache(maxsize=1)
def load_rates():
    r = pd.read_csv(DATA / "rates" / "rate_best_daily.csv", index_col=0, parse_dates=True)
    r.index = pd.DatetimeIndex(r.index).normalize()
    return r.ffill()


def load_4c_trades():
    for f in TRADES_4C:
        if f.exists():
            t = pd.read_csv(f)
            t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
            t["exit_time"] = pd.to_datetime(t["exit_time"], utc=True)
            return t
    return None


# --------------------------------------------------------------------------- #
# PART 1 - rollover financing
# --------------------------------------------------------------------------- #

def swap_pips_per_night(pair: str, date: pd.Timestamp, direction: int,
                        price: float, p: Params) -> float:
    """Financing for holding `direction` overnight, expressed in pips.

    A long position earns the base rate and pays the quote rate; a short does the
    reverse. The broker's markup is subtracted whichever way the position faces,
    so it is a cost on both sides.

        annual_rate_edge = direction * (r_base - r_quote) - markup
        pips_per_night   = price * annual_rate_edge/100 / 360 / pip_size

    Returns a SIGNED value: positive means the position is paid to be held.
    """
    base, quote = pair[:3], pair[3:]
    base = {"CNH": "CNY"}.get(base, base)
    quote = {"CNH": "CNY"}.get(quote, quote)
    r = load_rates()
    d = pd.Timestamp(date).normalize().tz_localize(None)
    if base not in r.columns or quote not in r.columns:
        return np.nan
    sub = r.loc[:d]
    if sub.empty:
        return np.nan
    rb, rq = sub[base].iloc[-1], sub[quote].iloc[-1]
    if not np.isfinite(rb) or not np.isfinite(rq):
        return np.nan
    edge = direction * (rb - rq) - p.broker_markup_pct
    return price * (edge / 100.0) / 360.0 / pip_size(pair)


def nights_held(entry: pd.Timestamp, exit_: pd.Timestamp) -> int:
    """Count 22:00 UTC rollover crossings, charging Wednesday triple."""
    n = 0
    t = entry.normalize() + pd.Timedelta(hours=ROLLOVER_HOUR_UTC)
    if t < entry:
        t += pd.Timedelta(days=1)
    while t < exit_:
        if t.weekday() < 5:                     # no rollover on the weekend itself
            n += 3 if t.weekday() == TRIPLE_WEEKDAY else 1
        t += pd.Timedelta(days=1)
    return n


def part1_rollover(p: Params, hold_days: list[int]):
    """How much does financing cost 4c if its trades are allowed to run?

    The same-day sleeve is flat at 20:00 UTC and never crosses 22:00, so its
    financing bill is exactly zero. Every extra day adds one crossing (three on
    Wednesday). This prices the multi-day hold BEFORE building it.
    """
    t = load_4c_trades()
    if t is None:
        print("  No 4c trade tape found - run phase_4c_carry_crash_breakout.py --sim first.")
        return None

    print(f"  4c tape: {len(t)} trades, {t.pair.nunique()} pairs")
    print(f"  current exit convention: all trades flat by 20:00 UTC "
          f"=> {int((t.exit_time - t.entry_time).dt.days.gt(0).sum())} trades cross midnight, "
          f"0 cross the 22:00 rollover\n")

    # Financing is priced PER TRADE, from that trade's own date, direction and
    # price. Pricing a pair from a single representative date would be badly
    # wrong here: 2021-2026 spans the entire global hiking cycle, so a pair's
    # rate differential - and in some cases its SIGN - changes within the sample.
    t = t.copy()
    t["swap_pips_night"] = [
        swap_pips_per_night(tr.pair, tr.entry_time, int(tr.direction), tr.entry_price, p)
        for tr in t.itertuples()
    ]
    t["swap_r_night"] = t.swap_pips_night / t.stop_pips

    print("  Nightly financing on the side 4c actually traded (negative = we pay):")
    print(f"  {'pair':<8} {'n':>5} {'dir':>5} {'carry%':>8} {'pips/night':>11} "
          f"{'R/night':>10} {'pays%':>7}")
    rows = []
    for pair, g in t.groupby("pair"):
        rows.append({"pair": pair, "n": len(g),
                     "mean_direction": round(float(g.direction.mean()), 2),
                     "mean_carry": round(float(g.carry.mean()), 2),
                     "swap_pips_night": round(float(g.swap_pips_night.mean()), 3),
                     "mean_stop_pips": round(float(g.stop_pips.mean()), 1),
                     "swap_r_per_night": round(float(g.swap_r_night.mean()), 5),
                     "pct_trades_paying": round(100 * float((g.swap_pips_night < 0).mean()), 1)})
        print(f"  {pair:<8} {len(g):>5} {g.direction.mean():>5.1f} {g.carry.mean():>8.2f} "
              f"{g.swap_pips_night.mean():>11.3f} {g.swap_r_night.mean():>10.5f} "
              f"{100 * (g.swap_pips_night < 0).mean():>6.1f}%")
    per_pair = pd.DataFrame(rows)
    print(f"  {'ALL':<8} {len(t):>5} {'':>5} {t.carry.mean():>8.2f} "
          f"{t.swap_pips_night.mean():>11.3f} {t.swap_r_night.mean():>10.5f} "
          f"{100 * (t.swap_pips_night < 0).mean():>6.1f}%")

    # Cost of the proposed hold extension.
    print("\n  Cost of extending the hold, charged against 4c's measured edge:")
    print("  (4c same-day mean is +0.0957 R/trade; financing is a pure subtraction)")
    print(f"\n  {'hold':>6} {'nights':>8} {'swap R/trade':>14} {'net R/trade':>13} "
          f"{'edge kept':>11}")
    base_r = 0.0957
    out = []
    for hd in hold_days:
        # A d-day hold crosses d rollovers on average, with 1/5 of them Wednesday
        # (triple), so the expected multiplier is d * (4/5*1 + 1/5*3) = d * 1.4.
        nights = hd * 1.4 if hd > 0 else 0.0
        swap_r = float(t.swap_r_night.mean() * nights)      # trade-weighted
        net = base_r + swap_r
        out.append({"hold_days": hd, "exp_nights": round(nights, 2),
                    "swap_r_per_trade": round(swap_r, 5),
                    "net_r_per_trade": round(net, 5),
                    "edge_kept_pct": round(100 * net / base_r, 1)})
        print(f"  {hd:>6} {nights:>8.1f} {swap_r:>14.5f} {net:>13.5f} "
              f"{100 * net / base_r:>10.1f}%")
    ext = pd.DataFrame(out)

    # Sensitivity to the one parameter we are least sure of.
    print("\n  Sensitivity to the broker markup (3-day hold):")
    print(f"  {'markup %/yr':>12} {'swap R/trade':>14} {'net R/trade':>13} {'edge kept':>11}")
    sens = []
    for mk in (0.0, 0.25, 0.50, 1.0, 2.0):
        pp = Params(commission_per_lot=p.commission_per_lot,
                    slippage_pips=p.slippage_pips, broker_markup_pct=mk)
        sr = [swap_pips_per_night(tr.pair, tr.entry_time, int(tr.direction),
                                  tr.entry_price, pp) / tr.stop_pips
              for tr in t.itertuples()]
        swap_r = float(np.nanmean(sr) * 3 * 1.4)
        sens.append({"markup_pct_yr": mk, "swap_r_per_trade": round(swap_r, 5),
                     "net_r": round(base_r + swap_r, 5),
                     "edge_kept_pct": round(100 * (base_r + swap_r) / base_r, 1)})
        print(f"  {mk:>12.2f} {swap_r:>14.5f} {base_r + swap_r:>13.5f} "
              f"{100 * (base_r + swap_r) / base_r:>10.1f}%")

    OUT.mkdir(parents=True, exist_ok=True)
    per_pair.to_csv(OUT / "swap_per_pair.csv", index=False)
    ext.to_csv(OUT / "hold_extension_cost.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "markup_sensitivity.csv", index=False)
    return per_pair, ext


# --------------------------------------------------------------------------- #
# PART 2 - anti-lookahead / intrabar path audit
# --------------------------------------------------------------------------- #

def part2_lookahead(p: Params):
    """Audit the execution assumptions our intrabar fills actually rely on.

    The paper enforces close_t -> open_t+1 fills, which removes all intrabar
    ambiguity at the price of realism (a stop order genuinely does fill intrabar).
    Our convention is the realistic one, but it has two failure modes that a
    close-to-open contract does not:

      GAP ENTRY  - the bar that triggers the breakout opens already beyond the
                   level, so our assumed fill AT the level is optimistic.
      AMBIGUOUS  - stop and target both sit inside one bar's high-low range, so
                   which one filled first depends on a path we cannot observe.

    A high ambiguous rate would mean the backtest is resolving coin flips in its
    own favour. This counts them.
    """
    t = load_4c_trades()
    if t is None:
        print("  No 4c trade tape found.")
        return None

    rows = []
    for pair, g in t.groupby("pair"):
        bars = load_tf(pair, "M15")
        if bars.empty:
            bars = load_tf(pair, "H1")
        if bars.empty:
            continue
        ps = pip_size(pair)
        gap, ambig, n = 0, 0, 0
        for tr in g.itertuples():
            seg = bars.loc[(bars.index >= tr.entry_time) & (bars.index <= tr.exit_time)]
            if seg.empty:
                continue
            n += 1
            first = seg.iloc[0]
            # entry gap: did the triggering bar open past our assumed fill level?
            slip = (first["open"] - tr.entry_price) * tr.direction / ps
            if slip > 0.5:
                gap += 1
            # ambiguity: any single bar containing both exit levels
            lo = np.minimum(tr.stop_price, tr.tp_price)
            hi = np.maximum(tr.stop_price, tr.tp_price)
            both = ((seg["low"] <= lo) & (seg["high"] >= hi)).any()
            if both:
                ambig += 1
        if n:
            rows.append({"pair": pair, "n": n,
                         "gap_entry_pct": round(100 * gap / n, 2),
                         "ambiguous_exit_pct": round(100 * ambig / n, 2)})
            print(f"  {pair:<8} n={n:<5} gap entries {100 * gap / n:>6.2f}%   "
                  f"ambiguous exits {100 * ambig / n:>6.2f}%")
    df = pd.DataFrame(rows)
    if not df.empty:
        w = df.n / df.n.sum()
        print(f"\n  weighted: gap entries {float((df.gap_entry_pct * w).sum()):.2f}%, "
              f"ambiguous exits {float((df.ambiguous_exit_pct * w).sum()):.2f}%")
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT / "execution_audit.csv", index=False)
    return df


# --------------------------------------------------------------------------- #
# PART 3 - decomposable cost attribution
# --------------------------------------------------------------------------- #

def part3_attribution(p: Params):
    """Split the lumped cost into its components, per the paper's reward-
    decomposition idea applied to accounting instead of to a learning signal.

    Point of the exercise: knowing WHICH component dominates tells you what to
    negotiate or re-engineer. A spread-dominated book wants a different broker; a
    commission-dominated book wants bigger stops or a volume tier.
    """
    t = load_4c_trades()
    if t is None:
        print("  No 4c trade tape found.")
        return None

    rows = []
    for pair, g in t.groupby("pair"):
        stop = float(g.stop_pips.mean())
        c_comm, c_spr, c_slip = comm_pips(pair, p), spread_pips(pair), 2 * p.slippage_pips
        tot = c_comm + c_spr + c_slip
        rows.append({
            "pair": pair, "n": len(g), "mean_stop_pips": round(stop, 1),
            "commission_pips": round(c_comm, 3), "spread_pips": round(c_spr, 3),
            "slippage_pips": round(c_slip, 3), "total_pips": round(tot, 3),
            "cost_r": round(tot / stop, 4),
            "comm_share_pct": round(100 * c_comm / tot, 1),
            "spread_share_pct": round(100 * c_spr / tot, 1),
            "slip_share_pct": round(100 * c_slip / tot, 1),
        })
    df = pd.DataFrame(rows).sort_values("cost_r", ascending=False)
    print(df.to_string(index=False))
    w = df.n / df.n.sum()
    print(f"\n  trade-weighted cost_r = {float((df.cost_r * w).sum()):.4f} "
          f"of 4c's +0.0957 R gross edge "
          f"({100 * float((df.cost_r * w).sum()) / 0.0957:.1f}% of it)")
    print(f"  dominant component: commission {float((df.comm_share_pct * w).sum()):.1f}%, "
          f"spread {float((df.spread_share_pct * w).sum()):.1f}%, "
          f"slippage {float((df.slip_share_pct * w).sum()):.1f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cost_attribution.csv", index=False)
    return df


# --------------------------------------------------------------------------- #
# PART 4 - the paper's benchmark table, on our data
# --------------------------------------------------------------------------- #

def part4_benchmarks(p: Params, pairs: list[str]):
    """Replicate the paper's Table 10 baselines under our own cost model.

    The paper found buy-and-hold, momentum and mean-reversion all negative on
    EURUSD hourly 2022-2025. If that reproduces here it is independent external
    support for our Phase 4c screen, which excluded the USD majors on cost
    grounds. Costs are charged on position changes at one-way cost.
    """
    rows = []
    for pair in pairs:
        df = load_tf(pair, "H1")
        if df.empty:
            continue
        c = df["close"]
        r = np.log(c).diff().fillna(0.0)
        one_way = (cost_pips(pair, p) / 2.0) * pip_size(pair) / c

        sigs = {
            "buy_and_hold": pd.Series(1.0, index=c.index),
            "momentum_20": np.sign(c - c.rolling(20, min_periods=20).mean()),
            "mean_rev_20": -np.sign(c - c.rolling(20, min_periods=20).mean()),
            "momentum_50": np.sign(c - c.rolling(50, min_periods=50).mean()),
            "mean_rev_50": -np.sign(c - c.rolling(50, min_periods=50).mean()),
        }
        for name, s in sigs.items():
            v = s.shift(1).fillna(0.0)                      # anti-lookahead
            turn = v.diff().abs().fillna(0.0)
            net = v * r - turn * one_way
            daily = net.groupby(net.index.date).sum()
            sd = daily.std(ddof=1)
            yrs = max(len(daily) / 252, 1e-9)
            eq = daily.cumsum()
            rows.append({
                "pair": pair, "strategy": name,
                "ret_pct_yr": round(float(net.sum() * 100 / yrs), 2),
                "sharpe": round(float(daily.mean() / sd * np.sqrt(252)), 3) if sd > 0 else np.nan,
                "maxdd_pct": round(float((eq - eq.cummax()).min() * 100), 2),
                "cost_drag_pct_yr": round(float((turn * one_way).sum() * 100 / yrs), 2),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    piv = df.pivot_table(index="strategy", values=["ret_pct_yr", "sharpe", "cost_drag_pct_yr"],
                         aggfunc="mean").round(3)
    print(df.to_string(index=False))
    print("\n  mean across pairs:")
    print(piv.to_string())
    print("\n  Paper's Table 10 on EURUSD H1 2022-2025, for comparison:")
    print("    buy-and-hold Sharpe -0.358 | momentum -1.355 | mean-reversion -0.807")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "benchmarks.csv", index=False)
    return df


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--hold_days", type=int, nargs="*", default=[0, 1, 2, 3, 5, 10])
    ap.add_argument("--pairs", nargs="*",
                    default=["EURUSD", "GBPUSD", "USDJPY", "AUDUSD"])
    ap.add_argument("--markup", type=float, default=0.50)
    args = ap.parse_args()
    p = Params(broker_markup_pct=args.markup)
    OUT.mkdir(parents=True, exist_ok=True)

    if 1 in args.part:
        print("=" * 100)
        print("PART 1 - ROLLOVER FINANCING: pricing the multi-day hold before building it")
        print("=" * 100)
        part1_rollover(p, args.hold_days)

    if 2 in args.part:
        print("\n" + "=" * 100)
        print("PART 2 - EXECUTION / INTRABAR PATH AUDIT")
        print("=" * 100)
        part2_lookahead(p)

    if 3 in args.part:
        print("\n" + "=" * 100)
        print("PART 3 - DECOMPOSABLE COST ATTRIBUTION")
        print("=" * 100)
        part3_attribution(p)

    if 4 in args.part:
        print("\n" + "=" * 100)
        print("PART 4 - BENCHMARK REPLICATION (paper's Table 10) UNDER OUR COSTS")
        print("=" * 100)
        part4_benchmarks(p, args.pairs)

    print(f"\nOutputs: {OUT}")


if __name__ == "__main__":
    main()
