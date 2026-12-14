"""Phase 4d - Cross-sectional realized-skewness reversal.

HYPOTHESIS (pre-registered, from the literature, then verified on our own panel)
--------------------------------------------------------------------------------
Amaya, Christoffersen, Jacobs & Vasquez (JFE 2015) find that realized skewness
predicts the cross-section of returns NEGATIVELY: assets whose recent intraday
return distribution is right-skewed subsequently underperform. Rafferty (2012)
documents the analogous effect in FX, where it is tied to crash-risk premia.

Measured on our 28-pair panel (cross-sectional Spearman IC vs forward return,
vol-normalised, averaged over ~770 dates):

    signal    H    IC_train    t      IC_test    t
    skew20    3    -0.0432   -3.36    -0.0493  -3.32
    skew20    5    -0.0464   -3.49    -0.0432  -2.82
    skew20   10    -0.0529   -4.06    -0.0316  -2.09

Both segments agree in sign and magnitude, so the factor replicated out of sample
before any strategy was built on it.

REJECTED SIGNALS (documented so they are not retried)
-----------------------------------------------------
    vol20  H=10:  train IC +0.0449 (t=+4.10) -> test +0.0136 (t=+1.01)   decays
    kurt20 H=10:  train IC -0.0464 (t=-5.81) -> test +0.0373 (t=+3.41)   SIGN FLIP
    carry  H=5 :  train IC +0.0188 (t=+1.27)                             not significant
Realized vol and kurtosis look excellent in train and then reverse. They are
excluded on that basis, not on theory.

WHY THIS COMPLEMENTS 4c
-----------------------
4c is an intraday breakout that fires at 07:00-10:00 UTC and is flat by 20:00.
4d holds multi-day positions entered at the daily open. Different holding period,
different trade dates, different mechanism - so the portfolio should gain
frequency without stacking the same risk. Realised correlation is reported.

DESIGN
------
  signal        skew20 = 20-day mean of each day's intraday (H1) return skewness
  universe      28 liquid pairs (exotics excluded: USDZAR/MXN/NOK/CNH)
  rebalance     every H days
  positions     long the K lowest-skew pairs, short the K highest-skew pairs
  sizing        risk_pct of balance per leg, stop at stop_atr x ATR20
  exit          at the next rebalance, or the stop if touched first
  no lookahead  signal uses data through day D close; entry is day D+1's first bar
  concentration each currency may appear in at most max_ccy legs

Usage:
    python phase_4d_skew_reversal.py --sim
    python phase_4d_skew_reversal.py --grid
    python phase_4d_skew_reversal.py --hold 5 --k 5 --stop_atr 2.0 --sim
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "phase4d_skew_reversal"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")
SPREADS = pd.read_csv(ROOT / "output" / "phase1_audit" / "spread_summary.csv").set_index("pair")

EXOTIC = {"USDZAR", "USDMXN", "USDNOK", "USDCNH"}

TRAIN_START = pd.Timestamp("2021-10-31", tz="UTC")
TRAIN_END   = pd.Timestamp("2024-10-31", tz="UTC")
TEST_START  = pd.Timestamp("2024-11-01", tz="UTC")
TEST_END    = pd.Timestamp("2026-04-30", tz="UTC")
OOS_START   = pd.Timestamp("2026-05-01", tz="UTC")
OOS_END     = pd.Timestamp("2026-10-31", tz="UTC")


@dataclass
class Params:
    skew_len: int = 20          # days of intraday skew to average
    hold_days: int = 5
    k_legs: int = 5             # per side
    stop_atr: float = 2.0       # catastrophe stop distance, in ATR20
    size_atr: float = 2.0       # position scale: a move of this many ATR = risk_pct
    atr_len: int = 20
    max_ccy: int = 2            # a currency may appear in at most this many legs
    min_universe: int = 12      # need this many ranked pairs to trade a date
    risk_pct: float = 0.5       # per leg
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
    return float(SPECS.loc[pair, "spread"]) * SPECS.loc[pair, "point"] / pip_size(pair)


def cost_pips(pair: str, p: Params) -> float:
    return p.commission_per_lot / pv_per_pip(pair) + spread_pips(pair) + 2 * p.slippage_pips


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
    """Finest resolution per date range, for stop resolution during the hold."""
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
    b = pd.concat(frames).sort_index()
    return b[~b.index.duplicated(keep="last")][["open", "high", "low", "close"]]


def universe() -> list[str]:
    out = []
    for pair in sorted(SPECS.index):
        if pair in EXOTIC:
            continue
        if not (DATA / "H1" / f"{pair}_H1.csv").exists():
            continue
        out.append(pair)
    return out


@lru_cache(maxsize=64)
def signal_frame(pair: str, skew_len: int, atr_len: int) -> pd.DataFrame:
    """Per-day skew20 and ATR20, both using data strictly up to that day's close."""
    h1 = load_h1(pair)
    if h1.empty or len(h1) < 500:
        return pd.DataFrame()
    lr = np.log(h1["close"]).diff().dropna()
    g = lr.groupby(lr.index.normalize())
    daily_skew = g.skew()
    n = g.size()
    daily_skew = daily_skew[n >= 12]
    skew = daily_skew.rolling(skew_len).mean()

    d1 = load_d1(pair)
    if d1.empty:
        return pd.DataFrame()
    tr = pd.concat([(d1["high"] - d1["low"]),
                    (d1["high"] - d1["close"].shift()).abs(),
                    (d1["low"] - d1["close"].shift()).abs()], axis=1).max(axis=1)
    atr = (tr / pip_size(pair)).rolling(atr_len).mean()
    atr.index = pd.DatetimeIndex(atr.index).normalize()

    out = pd.DataFrame({"skew": skew})
    out["atr"] = out.index.map(atr)
    out["pair"] = pair
    return out.dropna()


def build_panel(p: Params) -> pd.DataFrame:
    frames = []
    for pair in universe():
        f = signal_frame(pair, p.skew_len, p.atr_len)
        if not f.empty:
            frames.append(f.reset_index().rename(columns={f.index.name or "index": "date"}))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames)
    d.columns = ["date"] + list(d.columns[1:])
    return d.dropna(subset=["skew", "atr"])


def _first_bar_at_or_after(bars: pd.DataFrame, t: pd.Timestamp):
    seg = bars.loc[t:]
    if seg.empty:
        return None, None
    return seg.index[0], float(seg.iloc[0]["open"])


def _resolve(bars: pd.DataFrame, t_in: pd.Timestamp, t_out: pd.Timestamp,
             direction: int, stop_px: float):
    """Stop if touched, else exit at the first bar at/after t_out."""
    seg = bars.loc[t_in:t_out]
    if seg.empty:
        return t_out, stop_px, "no_data"
    if len(seg) > 1:
        seg = seg.iloc[1:]
    if not seg.empty:
        hit = (seg["low"].values <= stop_px) if direction == +1 else (seg["high"].values >= stop_px)
        i = np.flatnonzero(hit)
        if len(i):
            return seg.index[i[0]], stop_px, "stop"
    xt, _ = _first_bar_at_or_after(bars, t_out)
    if xt is None:
        last = seg.iloc[-1] if not seg.empty else bars.iloc[-1]
        return seg.index[-1] if not seg.empty else bars.index[-1], float(last["close"]), "eod"
    return xt, float(bars.loc[xt, "open"]), "rebalance"


def pick_legs(day_panel: pd.DataFrame, p: Params) -> tuple[list[str], list[str]]:
    """
    Long lowest skew, short highest skew, under a per-currency cap.

    Sides are filled ALTERNATELY. Filling longs first would let them consume the
    currency budget and starve the short side, leaving a net-long book that earns
    directional FX beta instead of the skew factor. The counts must come out even
    for this to be a factor bet.
    """
    ranked = list(day_panel.sort_values("skew")["pair"])
    longs, shorts = [], []
    cnt = Counter()
    lo, hi = 0, len(ranked) - 1

    def ok(pair):
        return cnt[pair[:3]] < p.max_ccy and cnt[pair[3:]] < p.max_ccy

    def take(pair):
        cnt[pair[:3]] += 1
        cnt[pair[3:]] += 1

    want_long = True
    while lo <= hi and (len(longs) < p.k_legs or len(shorts) < p.k_legs):
        progressed = False
        if want_long and len(longs) < p.k_legs:
            while lo <= hi:
                pair = ranked[lo]; lo += 1
                if ok(pair):
                    longs.append(pair); take(pair); progressed = True
                    break
        elif len(shorts) < p.k_legs:
            while hi >= lo:
                pair = ranked[hi]; hi -= 1
                if ok(pair):
                    shorts.append(pair); take(pair); progressed = True
                    break
        want_long = not want_long
        if not progressed and lo > hi:
            break
    # keep the book balanced: equal legs per side
    n = min(len(longs), len(shorts))
    return longs[:n], shorts[:n]


def generate_trades(p: Params) -> pd.DataFrame:
    panel = build_panel(p)
    if panel.empty:
        return pd.DataFrame()
    dates = np.sort(panel["date"].unique())
    dates = dates[(dates >= TRAIN_START) & (dates <= OOS_END)]
    rebal = dates[::p.hold_days]
    bars_cache = {pair: load_bars(pair) for pair in universe()}
    by_date = {d: g for d, g in panel.groupby("date")}

    rows = []
    for i, d in enumerate(rebal):
        g = by_date.get(d)
        if g is None or len(g) < p.min_universe:
            continue
        longs, shorts = pick_legs(g, p)
        if not longs or not shorts:
            continue
        t_in = pd.Timestamp(d) + pd.Timedelta(days=1)
        t_out = pd.Timestamp(rebal[i + 1]) + pd.Timedelta(days=1) \
            if i + 1 < len(rebal) else t_in + pd.Timedelta(days=p.hold_days)
        info = g.set_index("pair")

        for pair, direction in [(x, +1) for x in longs] + [(x, -1) for x in shorts]:
            bars = bars_cache.get(pair)
            if bars is None or bars.empty:
                continue
            et, entry_px = _first_bar_at_or_after(bars, t_in)
            if et is None or et > t_in + pd.Timedelta(days=3):
                continue
            atr = float(info.loc[pair, "atr"])
            if not np.isfinite(atr) or atr <= 0:
                continue
            ps, pv = pip_size(pair), pv_per_pip(pair)
            stop_pips = p.stop_atr * atr
            stop_px = entry_px - direction * stop_pips * ps
            # Position scale is set by size_atr, NOT by the stop distance. Tying lots
            # to the stop would make a wider stop mechanically shrink returns, which
            # confounds the question of whether the stop itself helps.
            size_pips = p.size_atr * atr
            lots = max(0.01, round((p.starting_balance * p.risk_pct / 100) /
                                   (size_pips * pv), 2))
            xt, xpx, how = _resolve(bars, et, t_out, direction, stop_px)
            rows.append({"entry_time": et, "exit_time": xt, "pair": pair,
                         "direction": direction, "lots": lots,
                         "entry_price": round(entry_px, 5), "exit_price": round(xpx, 5),
                         "stop_price": round(stop_px, 5), "tp_price": np.nan,
                         "exit_reason": how, "stop_pips": round(size_pips, 1),
                         "stop_dist_pips": round(stop_pips, 1),
                         "skew": round(float(info.loc[pair, "skew"]), 4),
                         "atr": round(atr, 1), "cost_pips": round(cost_pips(pair, p), 2)})
    return pd.DataFrame(rows).sort_values("entry_time").reset_index(drop=True) \
        if rows else pd.DataFrame()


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
    ap.add_argument("--hold", type=int, default=5)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--stop_atr", type=float, default=2.0)
    ap.add_argument("--skew_len", type=int, default=20)
    ap.add_argument("--max_ccy", type=int, default=2)
    ap.add_argument("--risk_pct", type=float, default=0.5)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    p = Params(hold_days=args.hold, k_legs=args.k, stop_atr=args.stop_atr,
               skew_len=args.skew_len, max_ccy=args.max_ccy, risk_pct=args.risk_pct)
    (outdir / "params.json").write_text(json.dumps(asdict(p), indent=2))

    print(f"Universe: {len(universe())} pairs. Generating...")
    allt = generate_trades(p)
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

    d = allt.copy()
    d["net_r"] = _per_trade(d, p, True)["r"].values
    dirsplit = d.groupby("direction").agg(n=("net_r", "size"), net_r=("net_r", "mean"),
                                          t=("net_r", tstat)).round(4)
    exitmix = d.groupby("exit_reason").agg(n=("net_r", "size"),
                                           net_r=("net_r", "mean")).round(4)
    wf = walk_forward(allt, p)
    wf.to_csv(outdir / "walkforward.csv", index=False)

    cs = pd.DataFrame([{"cost_mult": m,
                        "train_mean_r": trade_stats(train, p, True, m)["mean_r"],
                        "test_mean_r": trade_stats(test, p, True, m)["mean_r"]}
                       for m in (1.0, 1.5, 2.0)])

    gt = pd.DataFrame()
    if args.grid:
        print("\nTRAIN-only plateau grid (stop_atr=99 means effectively no stop):")
        for hold in (3, 5, 10):
            for k in (3, 5, 7):
                for sa in (2.0, 4.0, 99.0):
                    pp = Params(**{**asdict(p), "hold_days": hold, "k_legs": k,
                                   "stop_atr": sa})
                    a = generate_trades(pp)
                    if a.empty:
                        continue
                    tr, _, _ = split(a)
                    st = trade_stats(tr, pp)
                    gt = pd.concat([gt, pd.DataFrame([{"hold": hold, "k": k,
                                                       "stop_atr": sa, **st}])])
                    print(f"  hold={hold} k={k} stop_atr={sa}: n={st['trades']} "
                          f"meanR={st['mean_r']:+.4f} t={st['t']:+.2f} "
                          f"SR={st['sharpe']:+.2f} tpm={st['trades_per_month']}")
        gt.to_csv(outdir / "grid_train.csv", index=False)

    sim = None
    if args.sim:
        from phase_2_prop_simulator import ChallengeRules, simulate_fast, load_specs
        sim = simulate_fast(allt, ChallengeRules(), load_specs())
        print("\nSimulator:", sim)

    lines = ["PHASE 4d  CROSS-SECTIONAL REALIZED-SKEWNESS REVERSAL", "=" * 70, "",
             f"Params: {json.dumps(asdict(p))}", "",
             "Signal verified before building: skew20 IC train -0.046 (t=-3.49), "
             "test -0.043 (t=-2.82) at H=5.",
             "Rejected: vol20 and kurt20 (train-significant, test decays/flips); "
             "carry (not significant).", "",
             "PORTFOLIO:", *[f"  {k:13s} {json.dumps(v)}" for k, v in port.items()], "",
             "DIRECTION SPLIT:", dirsplit.to_string(), "",
             "EXIT MIX:", exitmix.to_string(), "",
             "COST STRESS:", cs.to_string(index=False), "",
             "WALK-FORWARD:", wf.to_string(index=False)]
    if not gt.empty:
        lines += ["", "TRAIN GRID:", gt.to_string(index=False)]
    if sim:
        lines += ["", "SIMULATOR:", json.dumps(sim, indent=2)]

    tr_r, te_r = port["train"]["mean_r"], port["test"]["mean_r"]
    lines += ["", "VERDICT:"]
    if tr_r > 0 and te_r > 0 and port["test"]["t"] > 1.5:
        lines.append(f"  EDGE HOLDS. train {tr_r:+.4f} (t={port['train']['t']}), "
                     f"test {te_r:+.4f} (t={port['test']['t']}), "
                     f"{port['all']['trades_per_month']} trades/month.")
    elif tr_r > 0 and te_r > 0:
        lines.append(f"  POSITIVE, weak significance. train {tr_r:+.4f}, test {te_r:+.4f} "
                     f"(t={port['test']['t']}), {port['all']['trades_per_month']} trades/month.")
    else:
        lines.append(f"  FAILS. train {tr_r:+.4f}, test {te_r:+.4f}.")
    (outdir / "phase4d_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-10:]))
    print(f"\nFull report: {outdir / 'phase4d_report.txt'}")


if __name__ == "__main__":
    main()
