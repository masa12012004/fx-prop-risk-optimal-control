"""Phase 7 - Risk scheduling: raising pass rate without touching the edge.

THE INSIGHT
-----------
A prop challenge is not a return-maximisation problem, it is a path-dependent
optimal-stopping problem with two absorbing barriers (+8% pass, -10% fail) and a
per-day barrier (-5%). For a FIXED edge, the risk SCHEDULE changes the probability
of hitting the good barrier first. Constant risk is almost never optimal.

Three effects we can exploit, none of which require a better strategy:

1. STOP AT TARGET. phase_2.simulate_fast sets hit_target and then keeps trading,
   so a window that reaches +8% and later breaches is scored as a FAIL. A real
   trader stops. Every pass rate we have measured so far is understated by this.

2. DE-RISK NEAR THE TARGET. At +6% with a 10% buffer you do not need more edge,
   you need to not give it back. Cutting risk once most of the target is banked
   trades a little speed for a lot of survival.

3. DE-RISK AFTER DRAWDOWN. The max-loss barrier is absolute. Risking the same
   dollar amount at -7% as at 0% is what converts a bad patch into a breach.
   Scaling risk by the REMAINING buffer makes the barrier asymptotically harder
   to touch (a form of fractional-Kelly discipline).

HOW THIS IS COMPUTED
--------------------
R-multiples are size independent, so each trade's outcome is precomputed ONCE as
    r        = net PnL / risked amount
    worst_r  = worst intrabar adverse excursion / risked amount
and then any risk policy can be replayed instantly by scaling r and worst_r. The
excursion uses the stitched M1->M15->H1 bars, which covers the full 5 years;
phase_2's version only consults M1 and so understates excursions on trades older
than the M1 window. This engine is therefore stricter than phase_2, not looser.

Breach logic mirrors phase_2.simulate_fast: each trade is evaluated at its floor
equity (balance + worst excursion - cost), against a 5%-of-start-of-day daily
limit and a 10%-of-starting-balance max limit.

Usage:
    python phase_7_risk_policy.py --build_tape
    python phase_7_risk_policy.py --horizons 30,60,90
    python phase_7_risk_policy.py --horizons 60 --detail
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "phase7_risk_policy"

SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")

SLEEVES = {
    "4c_carry_crash": (ROOT / "output" / "phase4c_final" / "trades_all.csv", 1.0),
    "4d_skew_rev":    (ROOT / "output" / "phase4d_h5k3" / "trades_all.csv", 0.5),
}

START_BAL = 100_000.0
TARGET_PCT = 8.0
DAILY_PCT = 5.0
MAX_PCT = 10.0
MIN_DAYS = 4
NY_TZ = "America/New_York"
RESET_HOUR = 17


def pip_size(pair): return SPECS.loc[pair, "point"] * 10.0
def pv_per_pip(pair): return SPECS.loc[pair, "trade_tick_value"] * 10.0


def _load(folder, pair, tf):
    f = DATA / folder / f"{pair}_{tf}.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    d.index = pd.DatetimeIndex(d.index).tz_localize("UTC")
    return d


@lru_cache(maxsize=64)
def load_bars(pair):
    m1, m15, h1 = _load("M1", pair, "M1"), _load("M15", pair, "M15"), _load("H1", pair, "H1")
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


def build_tape() -> pd.DataFrame:
    """Per-trade r and worst_r, size independent, plus the sleeve weight."""
    rows = []
    for name, (path, weight) in SLEEVES.items():
        if not path.exists():
            print(f"  ! missing {name}")
            continue
        t = pd.read_csv(path, parse_dates=["entry_time", "exit_time"])
        if "cost_pips" not in t.columns:
            t["cost_pips"] = 1.5
        print(f"  {name}: {len(t)} trades (weight {weight})")
        for _, tr in t.iterrows():
            ps = pip_size(tr.pair)
            bars = load_bars(tr.pair)
            move_pips = (tr.exit_price - tr.entry_price) * tr.direction / ps
            denom = tr.stop_pips
            if not denom or denom <= 0:
                continue
            r = (move_pips - tr.cost_pips) / denom
            worst_px = np.nan
            if not bars.empty:
                seg = bars.loc[tr.entry_time:tr.exit_time]
                if not seg.empty:
                    worst_px = seg["low"].min() if tr.direction == 1 else seg["high"].max()
            if not np.isfinite(worst_px):
                worst_px = tr.exit_price
            if np.isfinite(tr.stop_price):
                worst_px = max(worst_px, tr.stop_price) if tr.direction == 1 \
                    else min(worst_px, tr.stop_price)
            worst_pips = (worst_px - tr.entry_price) * tr.direction / ps
            worst_r = min(0.0, (worst_pips - tr.cost_pips) / denom)
            rows.append({"entry_time": tr.entry_time, "exit_time": tr.exit_time,
                         "pair": tr.pair, "sleeve": name, "weight": weight,
                         "r": r, "worst_r": worst_r})
    tape = pd.DataFrame(rows).sort_values("exit_time").reset_index(drop=True)
    # How much weighted risk was already open when each trade was entered. Computed
    # once from the full tape so the concurrency cap is a plain filter rather than a
    # path-dependent decision.
    ent = tape["entry_time"].values
    ext = tape["exit_time"].values
    wts = tape["weight"].values
    tape["concurrent_at_entry"] = [
        float(wts[(ent < ent[i]) & (ext > ent[i])].sum()) for i in range(len(tape))
    ]
    return tape


@dataclass
class Policy:
    name: str
    base_risk: float            # % of starting balance per trade
    stop_at_target: bool = True
    derisk_at: float = 1.01     # fraction of target banked before cutting (>1 = never)
    derisk_mult: float = 0.5
    buffer_scaled: bool = False  # scale risk by remaining max-loss buffer
    buffer_floor: float = 0.3    # never scale below this multiple
    post_target_mult: float = 0.1  # size once the target is banked but days are short
    # Daily circuit breaker: stop opening trades for the rest of the challenge-day
    # once the day is down this many % of start-of-day balance. The 5% DAILY limit is
    # the binding constraint in every sweep we have run (max-loss breaches stay under
    # 9% while daily breaches reach 75%), so capping the day is worth more than any
    # refinement of per-trade size. None disables.
    day_stop_pct: float | None = None
    # Cap on aggregate risk open at the same time, in units of base_risk. 4d holds 6
    # concurrent legs, so one bad session hits all of them together.
    max_concurrent_risk: float | None = None

    def risk_pct(self, profit_pct: float, hit: bool = False) -> float:
        # Target already banked but still short of min_trading_days: trade the
        # smallest size that still registers a trading day, so the pass cannot be
        # given back while waiting out the day count.
        if hit:
            return self.base_risk * self.post_target_mult
        r = self.base_risk
        if self.buffer_scaled:
            used = max(0.0, -profit_pct) / MAX_PCT        # 0 at flat, 1 at the barrier
            r *= max(self.buffer_floor, 1.0 - used)
        if profit_pct >= self.derisk_at * TARGET_PCT:
            r *= self.derisk_mult
        return r


def dkey(t: pd.Timestamp):
    return (t.tz_convert(NY_TZ) - pd.Timedelta(hours=RESET_HOUR)).date()


def replay(tape: pd.DataFrame, pol: Policy) -> dict:
    """Walk the tape under a risk policy. Mirrors phase_2 breach logic."""
    if tape.empty:
        return {"passed": False, "breach": "no_trades", "final_pct": 0.0, "days": 0,
                "trades": 0, "min_eq_pct": 0.0}
    bal = START_BAL
    sod = {}
    days = set()
    breach = None
    hit = False
    min_eq = bal
    used = 0
    max_floor = START_BAL * (1 - MAX_PCT / 100)

    for _, tr in tape.iterrows():
        profit_pct = 100 * (bal - START_BAL) / START_BAL
        # Stop at target ONLY once the minimum trading days are banked. Stopping the
        # instant +8% is reached can leave the account with 2-3 trading days and fail
        # the min_trading_days rule despite being up on the challenge - measured: at
        # 30d/2% risk, naive stop-at-target scored 22.6% vs 29.5% for not stopping.
        if hit and pol.stop_at_target and len(days) >= MIN_DAYS:
            break
        d = dkey(tr.entry_time)
        if d not in sod:
            sod[d] = bal
        # Daily circuit breaker: once the challenge-day is down day_stop_pct of its
        # start-of-day balance, open nothing further that day. A skipped trade does
        # not register a trading day.
        if pol.day_stop_pct is not None and \
                (bal - sod[d]) <= -(pol.day_stop_pct / 100) * sod[d]:
            continue
        # Concurrency cap: skip trades entered while too much risk is already open.
        if pol.max_concurrent_risk is not None and \
                "concurrent_at_entry" in tape.columns and \
                tr.concurrent_at_entry > pol.max_concurrent_risk:
            continue
        rp = pol.risk_pct(profit_pct, hit=hit)
        risk_usd = rp / 100 * START_BAL * tr.weight
        floor_eq = bal + risk_usd * tr.worst_r
        min_eq = min(min_eq, floor_eq)
        daily_floor = sod[d] * (1 - DAILY_PCT / 100)
        if floor_eq < daily_floor:
            breach = "daily_loss"; break
        if floor_eq < max_floor:
            breach = "max_loss"; break
        bal += risk_usd * tr.r
        days.add(d)
        used += 1
        if bal >= START_BAL * (1 + TARGET_PCT / 100):
            hit = True
    passed = hit and breach is None and len(days) >= MIN_DAYS
    return {"passed": passed, "breach": breach,
            "final_pct": round(100 * (bal - START_BAL) / START_BAL, 2),
            "days": len(days), "trades": used,
            "min_eq_pct": round(100 * (min_eq - START_BAL) / START_BAL, 2)}


def windows(tape, horizon_days, step_days):
    et = pd.to_datetime(tape["entry_time"], utc=True)
    cur, end = et.min(), et.max()
    while cur <= end - pd.Timedelta(days=horizon_days):
        w = tape[(et >= cur) & (et < cur + pd.Timedelta(days=horizon_days))]
        if not w.empty:
            yield w.reset_index(drop=True)
        cur += pd.Timedelta(days=step_days)


def evaluate(tape, pol, horizon, step):
    res = [replay(w, pol) for w in windows(tape, horizon, step)]
    if not res:
        return None
    d = pd.DataFrame(res)
    br = d["breach"].fillna("none")
    return {"policy": pol.name, "base_risk": pol.base_risk, "horizon": horizon,
            "windows": len(d), "pass_rate": round(100 * d.passed.mean(), 1),
            "breach_max": round(100 * (br == "max_loss").mean(), 1),
            "breach_daily": round(100 * (br == "daily_loss").mean(), 1),
            "median_final": round(d.final_pct.median(), 2),
            "p05_final": round(d.final_pct.quantile(0.05), 2),
            "mean_trades": round(d.trades.mean(), 1),
            "under_min_days": round(100 * (d.days < MIN_DAYS).mean(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="30,60,90")
    ap.add_argument("--risks", default="1.0,1.25,1.5,2.0,2.5")
    ap.add_argument("--step_days", type=int, default=3)
    ap.add_argument("--build_tape", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    tape_path = outdir / "tape.csv"
    if args.build_tape or not tape_path.exists():
        print("Building trade tape (computing worst intrabar excursion per trade)...")
        tape = build_tape()
        tape.to_csv(tape_path, index=False)
        print(f"  tape: {len(tape)} trades -> {tape_path}")
    else:
        tape = pd.read_csv(tape_path, parse_dates=["entry_time", "exit_time"])
        print(f"Loaded tape: {len(tape)} trades")
        if "concurrent_at_entry" not in tape.columns:
            # Cheap to derive; no need to re-walk the bars for worst_r.
            ent, ext = tape["entry_time"].values, tape["exit_time"].values
            wts = tape["weight"].values
            tape["concurrent_at_entry"] = [
                float(wts[(ent < ent[i]) & (ext > ent[i])].sum()) for i in range(len(tape))
            ]
            tape.to_csv(tape_path, index=False)
            print("  added concurrent_at_entry column")

    print(f"\nTape r stats: mean {tape.r.mean():+.4f}  worst_r mean {tape.worst_r.mean():+.4f}  "
          f"min worst_r {tape.worst_r.min():+.3f}")
    print(tape.groupby("sleeve").agg(n=("r", "size"), mean_r=("r", "mean"),
                                     mean_worst=("worst_r", "mean")).round(4).to_string())

    horizons = [int(x) for x in args.horizons.split(",")]
    risks = [float(x) for x in args.risks.split(",")]

    rows = []
    for h in horizons:
        print(f"\n=== horizon {h}d ===")
        for br in risks:
            pols = [
                Policy("A_flat_notarget", br, stop_at_target=False),
                Policy("B_flat_stop", br, stop_at_target=True),
                Policy("C_derisk75", br, derisk_at=0.75, derisk_mult=0.5),
                Policy("E_buffer", br, buffer_scaled=True),
                Policy("G_day25", br, day_stop_pct=2.5),
                Policy("H_day20", br, day_stop_pct=2.0),
                Policy("I_day15", br, day_stop_pct=1.5),
                Policy("J_day20_conc3", br, day_stop_pct=2.0, max_concurrent_risk=3.0),
                Policy("K_day20_derisk", br, day_stop_pct=2.0, derisk_at=0.75,
                       derisk_mult=0.5),
            ]
            line = []
            for p in pols:
                s = evaluate(tape, p, h, args.step_days)
                if s:
                    rows.append(s)
                    line.append(f"{p.name.split('_')[0]} {s['pass_rate']:>5.1f}%")
            print(f"  risk {br:>4.2f}%  " + "  ".join(line))

    res = pd.DataFrame(rows)
    res.to_csv(outdir / "policy_pass_rates.csv", index=False)

    print("\n" + "=" * 100)
    print("BEST POLICY BY HORIZON")
    print("=" * 100)
    best_lines = []
    for h in horizons:
        sub = res[res.horizon == h]
        b = sub.loc[sub.pass_rate.idxmax()]
        base = sub[(sub.policy == "A_flat_notarget")].pass_rate.max()
        print(f"  {h:>3}d: {b.pass_rate:>5.1f}%  policy={b.policy}  risk={b.base_risk}%  "
              f"(maxDD {b.breach_max}%, daily {b.breach_daily}%, median {b.median_final:+.2f}%)")
        print(f"        vs best constant-risk-no-stop: {base:>5.1f}%  "
              f"=> policy adds {b.pass_rate - base:+.1f} points")
        best_lines.append(f"{h}d: {b.pass_rate}% via {b.policy} @ {b.base_risk}% "
                          f"(constant-risk baseline {base}%)")

    lines = ["PHASE 7  RISK SCHEDULING", "=" * 70, "",
             "Policies:",
             "  A_flat_notarget  constant risk, keeps trading past +8% (phase_2 behaviour)",
             "  B_flat_stop      constant risk, STOPS once +8% is reached",
             "  C_derisk75       halve risk once 75% of the target is banked",
             "  D_derisk50       halve risk once 50% of the target is banked",
             "  E_buffer         risk scaled by remaining max-loss buffer",
             "  F_both           C + E together",
             "", "All policies except A stop at target.", "",
             "RESULTS:", res.to_string(index=False), "",
             "BEST BY HORIZON:", *best_lines]
    (outdir / "phase7_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nFull report: {outdir / 'phase7_report.txt'}")


if __name__ == "__main__":
    main()
