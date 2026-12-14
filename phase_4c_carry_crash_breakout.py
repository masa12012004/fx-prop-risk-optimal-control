"""Phase 4c - Carry-crash Asia-range breakout, generalised and honestly costed.

WHAT 4b ESTABLISHED
-------------------
On JPY crosses, a DOWNSIDE break of the Asia range follows through, while an
upside break mean-reverts intraday:

    shorts  n=433  net +0.149 R  t=+3.45   positive in EVERY year 2021-2026
    longs   n=512  net -0.025 R  t=-0.69

Economic reading: JPY crosses are positive-carry pairs. Carry positions are
negatively skewed - they grind up and crash down - so the break that goes
AGAINST the carry gets stop-cascade and deleveraging follow-through, while the
break that goes WITH the carry is just slow grind that gives back intraday.

THE GENERALISATION TESTED HERE
------------------------------
"Short the JPY cross" is a special case. The general rule is:

    Trade the break in the direction that UNWINDS the positive-carry position.
      base yield > quote yield  ->  long is the carry trade  ->  trade SHORT
      quote yield > base yield  ->  short is the carry trade ->  trade LONG

For every XXXJPY pair the base out-yields JPY, so this reduces to "short" and
reproduces 4b exactly. But it also admits pairs where the high-yielder is the
QUOTE currency - USDZAR, USDMXN, USDNOK - where the carry unwind is a pair
RALLY, so the rule flips to long. Direction is set from measured policy rates
per pair per day (data/rates/rate_best_daily.csv), not assigned by hand.

TWO HONESTY FIXES OVER 4b
-------------------------
1. COST now includes the measured spread. 4b charged commission + 0.6 pip of
   "extra slippage" and never charged the spread itself, which understated
   GBPJPY (median spread ~1.3-1.5 pips). 4c charges:

       cost_pips = commission_in_pips + median_spread_pips + 2 * slippage_pips

   using the per-pair spread measured in Phase 1. This is strictly harsher than
   4b, so it is a real test of whether the edge survives.

2. MIN STOP is derived per pair instead of a flat 50 pips. The binding
   constraint is cost expressed in R:

       cost_r = cost_pips / stop_pips  <=  max_cost_r
       =>  min_stop_pips = cost_pips / max_cost_r

   A pair is ELIGIBLE only if its own volatility can satisfy that together with
   the compression filter:

       required_adr = min_stop_pips / compression_max

   This replaces the hand-picked JPY universe with a mechanical screen, and it
   scales correctly to pairs quoted in very different pip terms (USDZAR needs a
   ~350 pip stop to carry the same cost burden that GBPJPY carries at ~50).

PROTOCOL
--------
Parameters are set on TRAIN only. Test and OOS are reported once at the end.
The grid exists to demonstrate a plateau, not to select a peak.

Train: 2021-10-31 .. 2024-10-31 | Test: 2024-11-01 .. 2026-04-30
OOS  : 2026-05-01 .. 2026-10-31

Usage:
    python phase_4c_carry_crash_breakout.py --sim
    python phase_4c_carry_crash_breakout.py --exotics --sim
    python phase_4c_carry_crash_breakout.py --grid
    python phase_4c_carry_crash_breakout.py --direction_mode fixed_short --sim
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
OUT = ROOT / "output" / "phase4c_carry_crash"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")
SPREADS = pd.read_csv(ROOT / "output" / "phase1_audit" / "spread_summary.csv").set_index("pair")

CCY_OF = {}          # filled lazily: pair -> (base, quote)

# Exotics are quarantined behind --exotics. Phase 1 flagged USDNOK/USDCNH/USDMXN/USDZAR
# as >5% spread/ADR, their swap costs are large and asymmetric, and they gap on
# local-session news we have no calendar for.
EXOTIC = {"USDZAR", "USDMXN", "USDNOK", "USDCNH"}

TRAIN_START = pd.Timestamp("2021-10-31", tz="UTC")
TRAIN_END   = pd.Timestamp("2024-10-31", tz="UTC")
TEST_START  = pd.Timestamp("2024-11-01", tz="UTC")
TEST_END    = pd.Timestamp("2026-04-30", tz="UTC")
OOS_START   = pd.Timestamp("2026-05-01", tz="UTC")
OOS_END     = pd.Timestamp("2026-10-31", tz="UTC")


@dataclass
class Params:
    # cost-derived admission rule
    max_cost_r: float = 0.035        # cost may not exceed 3.5% of the risked amount
    max_stop_mult_adr: float = 1.5   # reject absurd stops relative to the pair's ADR
    compression_max: float = 0.55
    adr_len: int = 20
    # direction
    direction_mode: str = "carry"    # carry | fixed_short | both
    min_abs_carry: float = 0.5       # require a real yield gap (pct pts) to call a side
    # window
    london_entry_h: int = 7
    entry_cutoff_h: int = 10
    flat_hour_utc: int = 20
    asia_start_h: int = 0
    asia_end_h: int = 7
    skip_monday: bool = True
    # geometry
    tp_mult: float = 1.5
    be_trigger_r: float = 0.5
    entry_buffer_pips: float = 2.0
    # sizing / costs
    risk_pct: float = 0.5
    starting_balance: float = 100_000.0
    commission_per_lot: float = 7.0
    slippage_pips: float = 0.3


def pip_size(pair: str) -> float:
    return SPECS.loc[pair, "point"] * 10.0


def pv_per_pip(pair: str) -> float:
    return SPECS.loc[pair, "trade_tick_value"] * 10.0


def spread_pips(pair: str) -> float:
    if pair in SPREADS.index:
        return float(SPREADS.loc[pair, "median_spread_pips"])
    # fall back to the broker's current quoted spread
    return float(SPECS.loc[pair, "spread"]) * SPECS.loc[pair, "point"] / pip_size(pair)


def cost_pips(pair: str, p: Params) -> float:
    """Full round-turn cost in pips: commission + spread + slippage both ways."""
    comm_pips = p.commission_per_lot / pv_per_pip(pair)
    return comm_pips + spread_pips(pair) + 2 * p.slippage_pips


def min_stop_pips(pair: str, p: Params) -> float:
    return cost_pips(pair, p) / p.max_cost_r


def _load(folder: str, pair: str, tf: str) -> pd.DataFrame:
    f = DATA / folder / f"{pair}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df


@lru_cache(maxsize=64)
def load_h1(pair: str) -> pd.DataFrame:  return _load("H1", pair, "H1")
@lru_cache(maxsize=64)
def load_m15(pair: str) -> pd.DataFrame: return _load("M15", pair, "M15")
@lru_cache(maxsize=64)
def load_m1(pair: str) -> pd.DataFrame:  return _load("M1", pair, "M1")
@lru_cache(maxsize=64)
def load_d1(pair: str) -> pd.DataFrame:  return _load("D1", pair, "D1")


@lru_cache(maxsize=64)
def load_bars(pair: str) -> pd.DataFrame:
    """Finest resolution per date range: H1 (5y) -> M15 (3y) -> M1 (1y)."""
    m1, m15, h1 = load_m1(pair), load_m15(pair), load_h1(pair)
    frames = []
    if not h1.empty:
        cut = m15.index.min() if not m15.empty else pd.Timestamp.max.tz_localize("UTC")
        frames.append(h1.loc[:cut - pd.Timedelta(hours=1)])
    if not m15.empty:
        cut = m1.index.min() if not m1.empty else pd.Timestamp.max.tz_localize("UTC")
        frames.append(m15.loc[m15.index < cut])
    if not m1.empty:
        frames.append(m1)
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    bars = pd.concat(frames).sort_index()
    return bars[~bars.index.duplicated(keep="last")][["open", "high", "low", "close"]]


@lru_cache(maxsize=1)
def load_rates() -> pd.DataFrame:
    r = pd.read_csv(DATA / "rates" / "rate_best_daily.csv", index_col=0, parse_dates=True)
    r.index = pd.DatetimeIndex(r.index).normalize()
    return r.ffill()


@lru_cache(maxsize=64)
def carry_series(pair: str) -> pd.Series:
    """base yield - quote yield, daily, forward-filled. Positive => long is the carry trade."""
    base, quote = pair[:3], pair[3:]
    base = {"CNH": "CNY"}.get(base, base)
    quote = {"CNH": "CNY"}.get(quote, quote)
    r = load_rates()
    if base not in r.columns or quote not in r.columns:
        return pd.Series(dtype=float)
    return (r[base] - r[quote]).dropna()


@lru_cache(maxsize=64)
def adr_series(pair: str, n: int) -> pd.Series:
    d1 = load_d1(pair)
    if d1.empty:
        return pd.Series(dtype=float)
    rng = (d1["high"] - d1["low"]) / pip_size(pair)
    adr = rng.rolling(n, min_periods=max(5, n // 2)).mean().shift(1)
    adr.index = pd.DatetimeIndex(adr.index).normalize()
    return adr.dropna()


def eligible_universe(p: Params, include_exotics: bool = False) -> pd.DataFrame:
    """Mechanical screen: can this pair's own volatility carry its own cost?"""
    rows = []
    for pair in sorted(SPECS.index):
        if not (DATA / "D1" / f"{pair}_D1.csv").exists():
            continue
        if pair in EXOTIC and not include_exotics:
            continue
        cp = cost_pips(pair, p)
        ms = min_stop_pips(pair, p)
        need_adr = ms / p.compression_max
        a = adr_series(pair, p.adr_len)
        if a.empty:
            continue
        adr_recent = float(a.tail(500).median())
        a_tr = a[(a.index >= TRAIN_START) & (a.index < TRAIN_END)]
        adr_train = float(a_tr.median()) if len(a_tr) else np.nan
        c = carry_series(pair)
        med_carry = float(c.tail(1000).median()) if len(c) else np.nan
        rows.append({"pair": pair, "cost_pips": round(cp, 2), "min_stop": round(ms, 1),
                     "need_adr": round(need_adr, 0), "adr_train": round(adr_train, 0),
                     "adr_recent": round(adr_recent, 0),
                     "median_carry": round(med_carry, 2) if med_carry == med_carry else np.nan,
                     "eligible": bool(adr_recent >= need_adr and adr_train >= need_adr)})
    return pd.DataFrame(rows).sort_values("adr_recent", ascending=False)


def asia_ranges(pair: str, p: Params) -> pd.DataFrame:
    h1 = load_h1(pair)
    if h1.empty:
        return pd.DataFrame()
    h = h1.loc[(h1.index.hour >= p.asia_start_h) & (h1.index.hour < p.asia_end_h)].copy()
    h["day"] = h.index.normalize()
    g = h.groupby("day").agg(asia_high=("high", "max"), asia_low=("low", "min"),
                             bars=("high", "size"))
    g = g[g["bars"] >= (p.asia_end_h - p.asia_start_h) - 1]
    g["range_pips"] = (g["asia_high"] - g["asia_low"]) / pip_size(pair)
    g["adr"] = g.index.map(adr_series(pair, p.adr_len))
    g["compression"] = g["range_pips"] / g["adr"]
    cs = carry_series(pair)
    g["carry"] = g.index.tz_localize(None).map(cs)
    return g.reset_index()


def _first_touch(bars, t0, t1, buy_level, sell_level, direction_filter):
    seg = bars.loc[t0:t1]
    if seg.empty:
        return None, 0, 0.0
    hi = seg.index[seg["high"].values >= buy_level] if direction_filter >= 0 else seg.index[:0]
    lo = seg.index[seg["low"].values <= sell_level] if direction_filter <= 0 else seg.index[:0]
    t_hi = hi[0] if len(hi) else None
    t_lo = lo[0] if len(lo) else None
    if t_hi is None and t_lo is None:
        return None, 0, 0.0
    if t_lo is None or (t_hi is not None and t_hi < t_lo):
        return t_hi, +1, buy_level
    if t_hi is None or t_lo < t_hi:
        return t_lo, -1, sell_level
    o = float(seg.loc[t_hi, "open"])
    up = abs(o - buy_level) < abs(o - sell_level)
    return t_hi, (+1 if up else -1), (buy_level if up else sell_level)


def _resolve_exit(bars, entry_t, flat_t, direction, entry_px, stop_px, tp_px, be_level):
    seg = bars.loc[entry_t:flat_t]
    if seg.empty:
        return flat_t, stop_px, "no_data"
    if len(seg) > 1:
        seg = seg.iloc[1:]
    if seg.empty:
        return flat_t, entry_px, "no_data"
    hi, lo, idx = seg["high"].values, seg["low"].values, seg.index
    if direction == +1:
        i_stop, i_tp = np.flatnonzero(lo <= stop_px), np.flatnonzero(hi >= tp_px)
        i_be = np.flatnonzero(hi >= be_level) if be_level is not None else np.array([], int)
    else:
        i_stop, i_tp = np.flatnonzero(hi >= stop_px), np.flatnonzero(lo <= tp_px)
        i_be = np.flatnonzero(lo <= be_level) if be_level is not None else np.array([], int)
    f_stop = i_stop[0] if len(i_stop) else None
    f_tp   = i_tp[0] if len(i_tp) else None
    f_be   = i_be[0] if len(i_be) else None
    if f_stop is not None and (f_be is None or f_stop <= f_be):
        if f_tp is not None and f_tp < f_stop:
            return idx[f_tp], tp_px, "tp"
        return idx[f_stop], stop_px, "stop"
    if f_be is not None:
        tail = (lo[f_be + 1:] <= entry_px) if direction == +1 else (hi[f_be + 1:] >= entry_px)
        i_bex = np.flatnonzero(tail)
        f_bex = (f_be + 1 + i_bex[0]) if len(i_bex) else None
        if f_tp is not None and (f_bex is None or f_tp <= f_bex):
            return idx[f_tp], tp_px, "tp"
        if f_bex is not None:
            return idx[f_bex], entry_px, "be_stop"
    elif f_tp is not None:
        return idx[f_tp], tp_px, "tp"
    return idx[-1], float(seg.iloc[-1]["close"]), "timeout"


def trade_direction(carry: float, p: Params) -> int:
    """Direction that unwinds the positive-carry position."""
    if p.direction_mode == "fixed_short":
        return -1
    if p.direction_mode == "both":
        return 0
    if carry != carry or abs(carry) < p.min_abs_carry:
        return 0 if False else 99          # 99 => skip the day (no clear carry side)
    return -1 if carry > 0 else +1


def generate_trades(pair: str, p: Params):
    g = asia_ranges(pair, p)
    bars = load_bars(pair)
    if g.empty or bars.empty:
        return pd.DataFrame()
    ps = pip_size(pair)
    pv = pv_per_pip(pair)
    ms = min_stop_pips(pair, p)
    cp = cost_pips(pair, p)
    rows = []

    for _, row in g.iterrows():
        day_ts = row["day"]
        if p.skip_monday and day_ts.weekday() == 0:
            continue
        if not (row["compression"] <= p.compression_max):
            continue
        d_allowed = trade_direction(row["carry"], p)
        if d_allowed == 99:
            continue

        buy_level  = row["asia_high"] + p.entry_buffer_pips * ps
        sell_level = row["asia_low"]  - p.entry_buffer_pips * ps
        t0 = day_ts + pd.Timedelta(hours=p.london_entry_h)
        t1 = day_ts + pd.Timedelta(hours=p.entry_cutoff_h)

        et, direction, fill_px = _first_touch(bars, t0, t1, buy_level, sell_level, d_allowed)
        if direction == 0:
            continue

        stop_px = (row["asia_low"] - p.entry_buffer_pips * ps) if direction == +1 \
            else (row["asia_high"] + p.entry_buffer_pips * ps)
        stop_pips = abs(fill_px - stop_px) / ps
        if stop_pips < ms or stop_pips > p.max_stop_mult_adr * row["adr"]:
            continue

        risk_px = abs(fill_px - stop_px)
        tp_px = fill_px + direction * risk_px * p.tp_mult
        be_level = fill_px + direction * risk_px * p.be_trigger_r if p.be_trigger_r > 0 else None
        lots = max(0.01, round((p.starting_balance * p.risk_pct / 100) / (stop_pips * pv), 2))
        flat_t = day_ts + pd.Timedelta(hours=p.flat_hour_utc)
        xt, xpx, how = _resolve_exit(bars, et, flat_t, direction, fill_px,
                                     stop_px, tp_px, be_level)
        rows.append({"entry_time": et, "exit_time": xt, "pair": pair, "direction": direction,
                     "lots": lots, "entry_price": round(fill_px, 5), "exit_price": round(xpx, 5),
                     "stop_price": round(stop_px, 5), "tp_price": round(tp_px, 5),
                     "exit_reason": how, "stop_pips": round(stop_pips, 1),
                     "range_pips": round(row["range_pips"], 1),
                     "compression": round(float(row["compression"]), 3),
                     "carry": round(float(row["carry"]), 2) if row["carry"] == row["carry"] else np.nan,
                     "cost_pips": round(cp, 2)})
    return pd.DataFrame(rows)


def _per_trade(trades: pd.DataFrame, p: Params, with_cost=True, cost_mult=1.0) -> pd.DataFrame:
    out = []
    for _, tr in trades.iterrows():
        ps, pv = pip_size(tr.pair), pv_per_pip(tr.pair)
        gross = (tr.exit_price - tr.entry_price) * tr.direction / ps * pv * tr.lots
        cost = (tr.cost_pips * cost_mult * pv * tr.lots) if with_cost else 0.0
        risk = tr.stop_pips * pv * tr.lots
        out.append({"net": gross - cost, "gross": gross,
                    "r": (gross - cost) / risk if risk else 0.0,
                    "gross_r": gross / risk if risk else 0.0,
                    "cost_r": cost / risk if risk else 0.0})
    return pd.DataFrame(out)


def tstat(x) -> float:
    x = np.asarray(x, float)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def trade_stats(trades: pd.DataFrame, p: Params, with_cost=True, cost_mult=1.0) -> dict:
    if trades.empty:
        return {"trades": 0, "win_pct": 0.0, "mean_r": 0.0, "sum_r": 0.0, "t": 0.0,
                "sharpe": 0.0, "max_dd_usd": 0.0, "sum_usd": 0.0, "gross_r": 0.0,
                "cost_r": 0.0, "profit_factor": 0.0, "trades_per_month": 0.0}
    s = _per_trade(trades, p, with_cost, cost_mult)
    cum = s["net"].cumsum()
    dd = float((cum - cum.cummax()).min())
    et = pd.to_datetime(trades["entry_time"], utc=True)
    months = max(1e-9, (et.max() - et.min()).days / 30.44)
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
            "t": round(tstat(s["r"]), 2),
            "sharpe": round(float(sharpe), 3),
            "max_dd_usd": round(dd, 2),
            "sum_usd": round(float(s["net"].sum()), 2),
            "gross_r": round(float(s["gross_r"].mean()), 4),
            "cost_r": round(float(s["cost_r"].mean()), 4),
            "profit_factor": round(float(gains / losses), 3) if losses else float("inf"),
            "trades_per_month": round(len(s) / months, 1)}


def split(trades: pd.DataFrame):
    if trades.empty:
        return trades, trades, trades
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    return (t[(t.entry_time >= TRAIN_START) & (t.entry_time < TRAIN_END)].reset_index(drop=True),
            t[(t.entry_time >= TEST_START) & (t.entry_time < TEST_END)].reset_index(drop=True),
            t[(t.entry_time >= OOS_START) & (t.entry_time < OOS_END)].reset_index(drop=True))


def build(pairs, p: Params) -> pd.DataFrame:
    frames = [generate_trades(pair, p) for pair in pairs]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).sort_values("entry_time").reset_index(drop=True)


def walk_forward(trades, p):
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t["q"] = t.entry_time.dt.to_period("Q").astype(str)
    return pd.DataFrame([{"quarter": q, **trade_stats(g.reset_index(drop=True), p)}
                         for q, g in t.groupby("q")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_cost_r", type=float, default=0.035)
    ap.add_argument("--compression_max", type=float, default=0.55)
    ap.add_argument("--tp", type=float, default=1.5)
    ap.add_argument("--be_trigger", type=float, default=0.5)
    ap.add_argument("--cutoff_h", type=int, default=10)
    ap.add_argument("--risk_pct", type=float, default=0.5)
    ap.add_argument("--direction_mode", choices=["carry", "fixed_short", "both"], default="carry")
    ap.add_argument("--min_abs_carry", type=float, default=0.5)
    ap.add_argument("--exotics", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    p = Params(max_cost_r=args.max_cost_r, compression_max=args.compression_max,
               tp_mult=args.tp, be_trigger_r=args.be_trigger, entry_cutoff_h=args.cutoff_h,
               risk_pct=args.risk_pct, direction_mode=args.direction_mode,
               min_abs_carry=args.min_abs_carry)
    (outdir / "params.json").write_text(json.dumps(asdict(p), indent=2))

    uni = eligible_universe(p, args.exotics)
    uni.to_csv(outdir / "universe_screen.csv", index=False)
    pairs = list(uni.loc[uni.eligible, "pair"])
    print("ELIGIBILITY SCREEN (cost-derived, no performance input):")
    print(uni.to_string(index=False))
    print(f"\nEligible: {pairs}\n")
    if not pairs:
        print("Nothing eligible.")
        return

    allt = build(pairs, p)
    if allt.empty:
        print("No trades.")
        return
    allt.to_csv(outdir / "trades_all.csv", index=False)
    train, test, oos = split(allt)

    port = {"all": trade_stats(allt, p), "train": trade_stats(train, p),
            "train_nocost": trade_stats(train, p, with_cost=False),
            "test": trade_stats(test, p), "oos": trade_stats(oos, p)}
    for k, v in port.items():
        print(f"{k:13s} {json.dumps(v)}")

    rows = []
    for pair, g in allt.groupby("pair"):
        tr, te, oo = split(g)
        for nm, seg in (("train", tr), ("test", te), ("oos", oo)):
            rows.append({"pair": pair, "segment": nm, **trade_stats(seg, p)})
    pair_sum = pd.DataFrame(rows)
    pair_sum.to_csv(outdir / "pair_summary.csv", index=False)

    wf = walk_forward(allt, p)
    wf.to_csv(outdir / "walkforward.csv", index=False)

    # cost stress: 1x, 1.5x, 2x the modelled cost
    cs = pd.DataFrame([{"cost_mult": m,
                        "train_mean_r": trade_stats(train, p, True, m)["mean_r"],
                        "train_sharpe": trade_stats(train, p, True, m)["sharpe"],
                        "test_mean_r": trade_stats(test, p, True, m)["mean_r"],
                        "test_sharpe": trade_stats(test, p, True, m)["sharpe"]}
                       for m in (1.0, 1.25, 1.5, 2.0)])
    cs.to_csv(outdir / "cost_stress.csv", index=False)

    d = allt.copy()
    d["net_r"] = _per_trade(d, p, True)["r"].values
    dirstats = d.groupby("direction").agg(n=("net_r", "size"), net_r=("net_r", "mean"),
                                          t=("net_r", tstat)).round(4)

    gt = pd.DataFrame()
    if args.grid:
        print("\nTRAIN-only plateau grid:")
        for mc in (0.025, 0.035, 0.05):
            for tp in (1.0, 1.5, 2.0):
                for be in (0.0, 0.5):
                    pp = Params(**{**asdict(p), "max_cost_r": mc, "tp_mult": tp,
                                   "be_trigger_r": be})
                    u = eligible_universe(pp, args.exotics)
                    pl = list(u.loc[u.eligible, "pair"])
                    a = build(pl, pp)
                    if a.empty:
                        continue
                    tr, _, _ = split(a)
                    st = trade_stats(tr, pp)
                    gt = pd.concat([gt, pd.DataFrame([{"max_cost_r": mc, "tp": tp, "be": be,
                                                       "pairs": len(pl), **st}])])
                    print(f"  mc={mc} tp={tp} be={be}: n={st['trades']} "
                          f"meanR={st['mean_r']:+.4f} t={st['t']:+.2f} SR={st['sharpe']:+.2f}")
        gt.to_csv(outdir / "grid_train.csv", index=False)

    sim = None
    if args.sim:
        from phase_2_prop_simulator import ChallengeRules, simulate_fast, load_specs
        sim = simulate_fast(allt, ChallengeRules(), load_specs())
        print("\nSimulator:", sim)

    lines = ["PHASE 4c  CARRY-CRASH ASIA BREAKOUT", "=" * 70, "",
             f"direction_mode={p.direction_mode}  max_cost_r={p.max_cost_r}  "
             f"compression_max={p.compression_max}  tp={p.tp_mult}  be={p.be_trigger_r}",
             f"Cost model: commission + MEASURED spread + 2x{p.slippage_pips} slippage (harsher than 4b)",
             f"Eligible universe ({len(pairs)}): {', '.join(pairs)}", "",
             "ELIGIBILITY SCREEN:", uni.to_string(index=False), "",
             "PORTFOLIO:", *[f"  {k:13s} {json.dumps(v)}" for k, v in port.items()], "",
             "DIRECTION SPLIT:", dirstats.to_string(), "",
             "PER-PAIR:", pair_sum[["pair", "segment", "trades", "win_pct", "mean_r", "t",
                                    "sharpe"]].to_string(index=False), "",
             "COST STRESS:", cs.to_string(index=False), "",
             "WALK-FORWARD:", wf.to_string(index=False)]
    if not gt.empty:
        lines += ["", "TRAIN GRID:", gt.to_string(index=False)]
    if sim:
        lines += ["", "SIMULATOR:", json.dumps(sim, indent=2)]

    tr_r, te_r, oo_r = port["train"]["mean_r"], port["test"]["mean_r"], port["oos"]["mean_r"]
    tpm = port["all"]["trades_per_month"]
    lines += ["", "VERDICT:"]
    if tr_r > 0 and te_r > 0 and port["test"]["t"] > 1.5:
        lines.append(f"  EDGE HOLDS OUT OF SAMPLE. train {tr_r:+.4f} (t={port['train']['t']}), "
                     f"test {te_r:+.4f} (t={port['test']['t']}), oos {oo_r:+.4f}. "
                     f"{tpm} trades/month.")
    elif tr_r > 0 and te_r > 0:
        lines.append(f"  POSITIVE BUT NOT YET SIGNIFICANT OOS. train {tr_r:+.4f}, test {te_r:+.4f} "
                     f"(t={port['test']['t']}), oos {oo_r:+.4f}. {tpm} trades/month.")
    else:
        lines.append(f"  FAILS. train {tr_r:+.4f}, test {te_r:+.4f}, oos {oo_r:+.4f}.")
    (outdir / "phase4c_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-14:]))
    print(f"\nFull report: {outdir / 'phase4c_report.txt'}")


if __name__ == "__main__":
    main()
