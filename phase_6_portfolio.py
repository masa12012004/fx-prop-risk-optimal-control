"""Phase 6 - Portfolio construction and combined challenge pass rate.

Two validated edges exist:
    4c  carry-crash Asia breakout   intraday, 07-10 UTC entry, flat by 20:00
    4d  realized-skew reversal      multi-day, entered at the daily open

They were designed to be structurally different, but "designed to be" is not
evidence. This measures the realised correlation of their daily PnL, then runs
the combined book through the Phase-2 rule engine over real rolling windows.

Why correlation is the whole point: a prop challenge is a drawdown-constrained
problem. Two edges at ~1 R/month each with correlation 0 give a combined book
with ~1.4x the return per unit of drawdown, which raises pass rate far more than
the extra R alone would suggest. If they turn out correlated, stacking them adds
risk without adding much pass probability and we need a third, different family.

Allocation modes:
    equal      same risk per trade in both sleeves
    invvol     risk inversely proportional to each sleeve's daily PnL volatility
    custom     --weights 1.0,0.6

Usage:
    python phase_6_portfolio.py --sim
    python phase_6_portfolio.py --horizons 30,60,90 --risks 0.5,0.75,1.0,1.5,2.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase_2_prop_simulator import ChallengeRules, simulate_fast, load_specs

ROOT = Path(__file__).parent
OUT = ROOT / "output" / "phase6_portfolio"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")

SLEEVES = {
    "4c_carry_crash": ROOT / "output" / "phase4c_final" / "trades_all.csv",
    "4d_skew_rev":    ROOT / "output" / "phase4d_h5k3" / "trades_all.csv",
}


def pip_size(pair): return SPECS.loc[pair, "point"] * 10.0
def pv_per_pip(pair): return SPECS.loc[pair, "trade_tick_value"] * 10.0


def net_pnl(trades: pd.DataFrame) -> pd.Series:
    """Per-trade net USD PnL using each file's own cost_pips column."""
    out = []
    for _, tr in trades.iterrows():
        ps, pv = pip_size(tr.pair), pv_per_pip(tr.pair)
        gross = (tr.exit_price - tr.entry_price) * tr.direction / ps * pv * tr.lots
        cost = tr.get("cost_pips", 1.5) * pv * tr.lots
        out.append(gross - cost)
    return pd.Series(out, index=trades.index)


def daily_series(trades: pd.DataFrame) -> pd.Series:
    p = net_pnl(trades)
    idx = pd.to_datetime(trades["exit_time"], utc=True).dt.normalize()
    return p.groupby(idx).sum()


def load_sleeves() -> dict[str, pd.DataFrame]:
    out = {}
    for name, path in SLEEVES.items():
        if not path.exists():
            print(f"  ! missing {name}: {path}")
            continue
        t = pd.read_csv(path, parse_dates=["entry_time", "exit_time"])
        t["sleeve"] = name
        if "cost_pips" not in t.columns:
            t["cost_pips"] = 1.5
        out[name] = t
        print(f"  {name}: {len(t)} trades")
    return out


def scale(trades: pd.DataFrame, mult: float) -> pd.DataFrame:
    t = trades.copy()
    t["lots"] = (t["lots"] * mult).round(2).clip(lower=0.01)
    return t


def rolling_windows(trades, horizon_days, step_days):
    et = pd.to_datetime(trades["entry_time"], utc=True)
    cur, end = et.min(), et.max()
    while cur <= end - pd.Timedelta(days=horizon_days):
        w = trades[(et >= cur) & (et < cur + pd.Timedelta(days=horizon_days))]
        if not w.empty:
            yield cur, w.reset_index(drop=True)
        cur += pd.Timedelta(days=step_days)


def pass_stats(trades, rules, specs, mult, horizon, step):
    rows = []
    for _, w in rolling_windows(trades, horizon, step):
        r = simulate_fast(scale(w, mult), rules, specs)
        rows.append({"passed": bool(r.get("passed")), "breach": r.get("breach_type"),
                     "final": r.get("final_pnl_pct", 0.0),
                     "days": r.get("trading_days", 0)})
    if not rows:
        return None
    d = pd.DataFrame(rows)
    br = d["breach"].fillna("none")
    return {"windows": len(d), "pass_rate": round(100 * d.passed.mean(), 1),
            "breach_max": round(100 * (br == "max_loss").mean(), 1),
            "breach_daily": round(100 * (br == "daily_loss").mean(), 1),
            "median_final": round(d["final"].median(), 2),
            "p05_final": round(d["final"].quantile(0.05), 2),
            "p95_final": round(d["final"].quantile(0.95), 2),
            "under_min_days": round(100 * (d["days"] < rules.min_trading_days).mean(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="30,60,90")
    ap.add_argument("--risks", default="0.4,0.5,0.75,1.0,1.25,1.5,2.0")
    ap.add_argument("--base_risk", type=float, default=0.5)
    ap.add_argument("--alloc", choices=["equal", "invvol", "custom"], default="equal")
    ap.add_argument("--weights", default="")
    ap.add_argument("--step_days", type=int, default=2)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    print("Loading sleeves:")
    sleeves = load_sleeves()
    if len(sleeves) < 2:
        print("Need both sleeves.")
        return

    # ---- correlation of daily PnL ----
    dailies = {k: daily_series(v) for k, v in sleeves.items()}
    aligned = pd.DataFrame(dailies).fillna(0.0)
    overlap = pd.DataFrame(dailies).dropna()
    corr_all = aligned.corr()
    corr_ovl = overlap.corr() if len(overlap) > 10 else None

    print("\nDaily PnL correlation (zero-filled, i.e. including non-trading days):")
    print(corr_all.round(3).to_string())
    if corr_ovl is not None:
        print(f"\nCorrelation on the {len(overlap)} days BOTH sleeves traded:")
        print(corr_ovl.round(3).to_string())

    names = list(sleeves)
    rho = float(corr_all.loc[names[0], names[1]])
    ann = {}
    for k, s in dailies.items():
        ann[k] = {"trading_days": int(len(s)),
                  "mean_daily_usd": round(float(s.mean()), 2),
                  "std_daily_usd": round(float(s.std()), 2),
                  "sharpe": round(float(s.mean() / s.std() * np.sqrt(252)), 3)
                  if s.std() else 0.0,
                  "total_usd": round(float(s.sum()), 2)}
    print("\nPer-sleeve daily stats:")
    for k, v in ann.items():
        print(f"  {k:16s} {json.dumps(v)}")

    # ---- allocation ----
    if args.alloc == "equal":
        w = {k: 1.0 for k in names}
    elif args.alloc == "invvol":
        vols = {k: (dailies[k].std() or 1.0) for k in names}
        inv = {k: 1.0 / vols[k] for k in names}
        m = max(inv.values())
        w = {k: inv[k] / m for k in names}
    else:
        parts = [float(x) for x in args.weights.split(",")]
        w = dict(zip(names, parts))
    print(f"\nAllocation ({args.alloc}): {json.dumps({k: round(v,3) for k,v in w.items()})}")

    combo = pd.concat([scale(sleeves[k], w[k]) for k in names]).sort_values("entry_time")
    combo = combo.reset_index(drop=True)
    combo.to_csv(outdir / "trades_combined.csv", index=False)

    comb_daily = daily_series(combo)
    comb_sharpe = float(comb_daily.mean() / comb_daily.std() * np.sqrt(252)) \
        if comb_daily.std() else 0.0
    print(f"\nCombined book: {len(combo)} trades, daily Sharpe {comb_sharpe:.3f} "
          f"(sleeves: {', '.join(f'{k}={ann[k]['sharpe']:.2f}' for k in names)})")

    # ---- pass rates ----
    specs = load_specs()
    risks = [float(x) for x in args.risks.split(",")]
    horizons = [int(x) for x in args.horizons.split(",")]
    rows = []
    print()
    for h in horizons:
        rules = ChallengeRules(horizon_days=h)
        for r in risks:
            mult = r / args.base_risk
            for label, book in (("combined", combo), *[(k, sleeves[k]) for k in names]):
                st = pass_stats(book, rules, specs, mult, h, args.step_days)
                if st is None:
                    continue
                rows.append({"horizon": h, "risk_pct": r, "book": label, **st})
            c = [x for x in rows if x["horizon"] == h and x["risk_pct"] == r
                 and x["book"] == "combined"][0]
            sl = {x["book"]: x["pass_rate"] for x in rows
                  if x["horizon"] == h and x["risk_pct"] == r and x["book"] != "combined"}
            print(f"h={h:>3}d risk {r:>4.2f}%  COMBINED {c['pass_rate']:>5.1f}%  "
                  f"(maxDD {c['breach_max']:>4.1f}% daily {c['breach_daily']:>4.1f}%)  "
                  f"| sleeves " + "  ".join(f"{k.split('_')[0]} {v:>5.1f}%"
                                            for k, v in sl.items()))
    res = pd.DataFrame(rows)
    res.to_csv(outdir / "pass_rates.csv", index=False)

    best = {}
    for h in horizons:
        sub = res[(res.horizon == h) & (res.book == "combined")]
        if len(sub):
            b = sub.loc[sub.pass_rate.idxmax()]
            best[h] = {"risk_pct": float(b.risk_pct), "pass_rate": float(b.pass_rate),
                       "breach_max": float(b.breach_max),
                       "breach_daily": float(b.breach_daily),
                       "median_final": float(b.median_final)}

    lines = ["PHASE 6  PORTFOLIO + COMBINED PASS RATE", "=" * 70, "",
             "Sleeves:", *[f"  {k}: {len(v)} trades  {json.dumps(ann[k])}"
                           for k, v in sleeves.items()], "",
             f"Daily PnL correlation between sleeves: {rho:+.3f}", "",
             "Correlation matrix (zero-filled):", corr_all.round(3).to_string(), ""]
    if corr_ovl is not None:
        lines += [f"Correlation on {len(overlap)} common trading days:",
                  corr_ovl.round(3).to_string(), ""]
    lines += [f"Combined daily Sharpe: {comb_sharpe:.3f}",
              f"Allocation: {args.alloc} {json.dumps({k: round(v,3) for k,v in w.items()})}", "",
              "PASS RATES:", res.to_string(index=False), "",
              "BEST BY HORIZON:", json.dumps(best, indent=2)]
    (outdir / "phase6_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print("\nBEST BY HORIZON (combined book):")
    for h, b in best.items():
        print(f"  {h:>3}d: {b['pass_rate']:>5.1f}% at risk {b['risk_pct']}%  "
              f"(maxDD breach {b['breach_max']}%, daily {b['breach_daily']}%, "
              f"median {b['median_final']:+.2f}%)")
    print(f"\nFull report: {outdir / 'phase6_report.txt'}")


if __name__ == "__main__":
    main()
