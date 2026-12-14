"""Phase 5 - Challenge-window Monte Carlo: what is the ACTUAL pass probability?

A strategy's mean R per trade does not tell you whether it passes a prop challenge.
What matters is the joint distribution of (profit reached, worst drawdown touched,
trading days used) inside a bounded window. This runs the Phase-2 rule engine over
many real 30-day windows and sweeps risk per trade.

Two sampling modes, both reported, because they answer different questions:

  ROLLING  - every actual calendar start date in the history, trades taken exactly
             as they occurred. Preserves real clustering, correlation and regime.
             This is the honest "what would have happened" estimate. Windows
             overlap, so treat the pass rate as an estimate, not N independent draws.

  BLOCK    - resample contiguous blocks of trades to build synthetic windows.
             Preserves short-range correlation while generating unseen orderings.
             Answers "how sensitive is the result to the particular sequence".

The key output is pass rate vs risk per trade. Pass rate is NOT monotonic in risk:
too little risk never reaches +8%, too much breaches the 10% max loss or the 5%
daily loss. There is an interior optimum and this finds it.

Usage:
    python phase_5_challenge_mc.py --trades output/phase4c_final/trades_all.csv
    python phase_5_challenge_mc.py --trades output/phase4b_short/trades_all.csv --horizon 60
    python phase_5_challenge_mc.py --trades ... --n_block 2000 --no_time_limit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase_2_prop_simulator import ChallengeRules, simulate_fast, load_specs

ROOT = Path(__file__).parent
OUT = ROOT / "output" / "phase5_challenge_mc"


def scale_lots(trades: pd.DataFrame, mult: float) -> pd.DataFrame:
    t = trades.copy()
    t["lots"] = (t["lots"] * mult).round(2).clip(lower=0.01)
    return t


def rolling_windows(trades: pd.DataFrame, horizon_days: int, step_days: int = 1):
    """Every real calendar start date, trades exactly as they happened."""
    et = pd.to_datetime(trades["entry_time"], utc=True)
    start, end = et.min(), et.max()
    cur = start
    while cur <= end - pd.Timedelta(days=horizon_days):
        w = trades[(et >= cur) & (et < cur + pd.Timedelta(days=horizon_days))]
        if not w.empty:
            yield cur, w.reset_index(drop=True)
        cur += pd.Timedelta(days=step_days)


def block_windows(trades: pd.DataFrame, horizon_days: int, n: int, rng: np.random.Generator):
    """
    Resample contiguous blocks of trades into synthetic windows of about the same
    trade count as a real window. Keeps local correlation (same-day, same-pair
    clusters) while varying the ordering.
    """
    et = pd.to_datetime(trades["entry_time"], utc=True)
    span_days = max(1, (et.max() - et.min()).days)
    per_window = max(1, int(round(len(trades) * horizon_days / span_days)))
    block = max(1, per_window // 4)
    idx = np.arange(len(trades))
    for _ in range(n):
        picks = []
        while len(picks) < per_window:
            s = rng.integers(0, max(1, len(idx) - block))
            picks.extend(idx[s:s + block])
        picks = picks[:per_window]
        w = trades.iloc[picks].copy()
        # relabel times into one synthetic window so the day-based rules still apply
        base = pd.Timestamp("2025-01-06", tz="UTC")
        order = np.argsort(pd.to_datetime(w["entry_time"], utc=True).values)
        w = w.iloc[order].reset_index(drop=True)
        dur = pd.to_datetime(w["exit_time"], utc=True) - pd.to_datetime(w["entry_time"], utc=True)
        spacing = pd.Timedelta(days=horizon_days) / max(1, len(w))
        new_entry = [base + spacing * i for i in range(len(w))]
        w["entry_time"] = new_entry
        w["exit_time"] = [e + max(d, pd.Timedelta(minutes=1))
                          for e, d in zip(new_entry, dur)]
        yield w


def run_set(windows, rules: ChallengeRules, specs, mult: float) -> pd.DataFrame:
    rows = []
    for item in windows:
        w = item[1] if isinstance(item, tuple) else item
        tag = item[0] if isinstance(item, tuple) else None
        res = simulate_fast(scale_lots(w, mult), rules, specs)
        rows.append({"start": tag, "trades": res.get("num_trades", len(w)),
                     "passed": bool(res.get("passed")),
                     "breach": res.get("breach_type"),
                     "final_pct": res.get("final_pnl_pct", 0.0),
                     "min_equity": res.get("min_equity_seen", np.nan),
                     "hit_target": bool(res.get("hit_target")),
                     "trading_days": res.get("trading_days", 0)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, risk_pct: float, mode: str) -> dict:
    n = len(df)
    if n == 0:
        return {}
    br = df["breach"].fillna("none")
    return {"mode": mode, "risk_pct": risk_pct, "windows": n,
            "pass_rate": round(100 * df.passed.mean(), 1),
            "hit_target_rate": round(100 * df.hit_target.mean(), 1),
            "breach_max_loss": round(100 * (br == "max_loss").mean(), 1),
            "breach_daily": round(100 * (br == "daily_loss").mean(), 1),
            "breach_other": round(100 * (~br.isin(["none", "max_loss", "daily_loss"])).mean(), 1),
            "mean_final_pct": round(df.final_pct.mean(), 2),
            "median_final_pct": round(df.final_pct.median(), 2),
            "p05_final_pct": round(df.final_pct.quantile(0.05), 2),
            "p95_final_pct": round(df.final_pct.quantile(0.95), 2),
            "mean_trades": round(df.trades.mean(), 1),
            "pct_under_min_days": round(100 * (df.trading_days < 4).mean(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", required=True)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--base_risk", type=float, default=0.5,
                    help="risk per trade the trade file was generated at")
    ap.add_argument("--risks", default="0.25,0.5,0.75,1.0,1.5,2.0,3.0,4.0")
    ap.add_argument("--n_block", type=int, default=600)
    ap.add_argument("--step_days", type=int, default=2)
    ap.add_argument("--no_time_limit", action="store_true",
                    help="also report the unbounded-horizon case (modern firms have no time limit)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    trades = pd.read_csv(args.trades, parse_dates=["entry_time", "exit_time"])
    specs = load_specs()
    rules = ChallengeRules(horizon_days=args.horizon)
    rng = np.random.default_rng(args.seed)
    risks = [float(x) for x in args.risks.split(",")]

    print(f"Loaded {len(trades)} trades from {args.trades}")
    et = pd.to_datetime(trades["entry_time"], utc=True)
    print(f"Span {et.min().date()} .. {et.max().date()}  "
          f"({len(trades) / max(1, (et.max() - et.min()).days / 30.44):.1f} trades/month)\n")

    summaries, detail = [], {}
    for r in risks:
        mult = r / args.base_risk
        roll = run_set(rolling_windows(trades, args.horizon, args.step_days),
                       rules, specs, mult)
        s1 = summarize(roll, r, "rolling")
        summaries.append(s1)
        detail[f"rolling_{r}"] = roll
        blk = run_set(block_windows(trades, args.horizon, args.n_block, rng),
                      rules, specs, mult)
        s2 = summarize(blk, r, "block")
        summaries.append(s2)
        print(f"risk {r:>4.2f}%  rolling pass {s1['pass_rate']:>5.1f}%  "
              f"(maxDD breach {s1['breach_max_loss']:>5.1f}%, daily {s1['breach_daily']:>4.1f}%)  "
              f"| block pass {s2['pass_rate']:>5.1f}%  "
              f"| median final {s1['median_final_pct']:+.2f}%")

    sm = pd.DataFrame(summaries)
    sm.to_csv(outdir / f"pass_rate_h{args.horizon}.csv", index=False)
    for k, v in detail.items():
        v.to_csv(outdir / f"windows_{k}_h{args.horizon}.csv", index=False)

    # best risk by rolling pass rate
    roll_only = sm[sm["mode"] == "rolling"]
    best = roll_only.loc[roll_only.pass_rate.idxmax()]

    lines = ["PHASE 5  CHALLENGE-WINDOW MONTE CARLO", "=" * 70, "",
             f"Trade file: {args.trades}",
             f"Horizon: {args.horizon} days   Rules: 8% target, 5% daily DD, 10% max DD, "
             f"min 4 trading days",
             f"Trades: {len(trades)}  span {et.min().date()}..{et.max().date()}", "",
             "PASS RATE BY RISK PER TRADE:", sm.to_string(index=False), "",
             f"BEST RISK (rolling): {best.risk_pct}% -> pass rate {best.pass_rate}%",
             f"  hit-target rate {best.hit_target_rate}%  "
             f"max-loss breach {best.breach_max_loss}%  daily breach {best.breach_daily}%",
             f"  median window result {best.median_final_pct}%  "
             f"5th pct {best.p05_final_pct}%  95th pct {best.p95_final_pct}%"]

    if args.no_time_limit:
        print("\nUnbounded horizon (no time limit), rolling over 90/180/365d:")
        extra = []
        for h in (90, 180, 365):
            r2 = ChallengeRules(horizon_days=h)
            for r in risks:
                roll = run_set(rolling_windows(trades, h, max(3, args.step_days * 3)),
                               r2, specs, r / args.base_risk)
                s = summarize(roll, r, f"rolling_{h}d")
                extra.append(s)
                print(f"  h={h:>3}d risk {r:>4.2f}%  pass {s['pass_rate']:>5.1f}%  "
                      f"maxDD breach {s['breach_max_loss']:>5.1f}%")
        ex = pd.DataFrame(extra)
        ex.to_csv(outdir / "pass_rate_long_horizons.csv", index=False)
        lines += ["", "LONGER HORIZONS (most modern firms have no time limit):",
                  ex.to_string(index=False)]

    (outdir / f"phase5_report_h{args.horizon}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[-6:]))
    print(f"\nFull report: {outdir / f'phase5_report_h{args.horizon}.txt'}")


if __name__ == "__main__":
    main()
