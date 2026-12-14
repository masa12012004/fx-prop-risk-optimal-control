"""Phase 3 - Session, hour and weekday volatility profile.

Hypothesis to test:
    (a) FX moves are concentrated in London and NY sessions; Asia is dead for USD/EUR/GBP crosses.
    (b) Spread cost as a fraction of hourly realized volatility differs 5-10x between best and worst hours.
    (c) Daily volume (tick_volume proxy) peaks at 13:00-16:00 UTC (London+NY overlap).
    (d) Monday opens and Friday closes have different return/vol behaviour vs mid-week.
    (e) 21:00-22:00 UTC rollover should show a liquidity hole: wide spreads, low volume, few bars moving.

If (b) holds strongly, "trade only in high |ret|/spread hours" alone is a filter worth 20-40% in net
expectancy for the pairs it applies to.

Inputs:
    data/H1/<PAIR>_H1.csv   (5y)   -- primary tool: enough bars to average
    data/M15/<PAIR>_M15.csv (3y)   -- for finer spread profiling
    output/phase1_audit/symbol_specs.csv

Outputs (output/phase3_session/):
    hourly_profile_<PAIR>.csv    per hour: mean |ret|, median |ret|, mean range, mean tick_vol,
                                 mean spread (pts), spread/|ret| ratio, bar count
    hourly_profile_all.csv       stacked
    weekday_profile.csv          per pair x weekday: mean |ret|, mean range, sum tick_vol
    session_shares.csv           share of daily range coming from each session, per pair
    best_hours.csv               ranked table: top 6 trading hours per pair by |ret|/spread
    rollover_check.csv           21-22 UTC vs 09-15 UTC: median spread, median |ret|
    phase3_report.txt            interpretation + flagged pairs
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "phase3_session"
SPECS = pd.read_csv(ROOT / "output" / "phase1_audit" / "symbol_specs.csv").set_index("pair")

# UTC hour-of-day session labels (approximate; FX overlaps are fuzzy)
SESSIONS = {
    "Asia":    range(0, 7),       # Tokyo 00:00-07:00 UTC (winter)
    "London":  range(7, 12),      # 07:00-12:00 UTC
    "Overlap": range(12, 16),     # London/NY overlap 12:00-16:00 UTC (biggest moves)
    "NY":      range(16, 21),     # NY late 16:00-21:00 UTC
    "Rollover":range(21, 24),     # low-liquidity window around 21:00-22:00 rollover
}


def hour_to_session(h: int) -> str:
    for name, rng in SESSIONS.items():
        if h in rng: return name
    return "Other"


def load_h1(pair: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "H1" / f"{pair}_H1.csv", index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df


def load_m15(pair: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "M15" / f"{pair}_M15.csv", index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC")
    return df


def pip_size(pair: str) -> float:
    return SPECS.loc[pair, "point"] * 10.0


def hourly_profile(pair: str) -> pd.DataFrame:
    h1 = load_h1(pair)
    m15 = load_m15(pair)
    ps = pip_size(pair)
    pt = SPECS.loc[pair, "point"]

    ret = np.log(h1["close"]).diff()
    rng = (h1["high"] - h1["low"]) / ps              # bar range in pips
    tv  = h1["tick_volume"]

    # H1 spread column holds the broker's quoted spread for that bar in points
    # Convert to pips via /10 on 5/3-digit quotes
    sp_h1 = h1["spread"] / 10.0
    # Also use M15 spread (richer sample) resampled to hour-of-day
    sp_m15_pips = m15["spread"] / 10.0

    g = pd.DataFrame({
        "abs_ret": ret.abs(),
        "range_pips": rng,
        "tick_vol": tv,
        "spread_pips_h1": sp_h1,
    })
    hp = g.groupby(g.index.hour.rename("hour")).agg(
        bars=("abs_ret", "count"),
        mean_abs_ret=("abs_ret", "mean"),
        median_abs_ret=("abs_ret", "median"),
        mean_range_pips=("range_pips", "mean"),
        mean_tick_vol=("tick_vol", "mean"),
        median_spread_pips=("spread_pips_h1", "median"),
    )
    hp["median_spread_m15"] = sp_m15_pips.groupby(sp_m15_pips.index.hour).median()
    hp["spread_per_range"] = hp["median_spread_m15"] / hp["mean_range_pips"].replace(0, np.nan)
    hp = hp.reset_index()
    hp["session"] = [hour_to_session(h) for h in hp["hour"]]
    hp["pair"] = pair
    return hp


def weekday_profile(pair: str) -> pd.DataFrame:
    d1 = pd.read_csv(DATA / "D1" / f"{pair}_D1.csv", index_col=0, parse_dates=True)
    d1.index = pd.DatetimeIndex(d1.index).tz_localize("UTC")
    ps = pip_size(pair)
    ret = np.log(d1["close"] / d1["open"])
    rng = (d1["high"] - d1["low"]) / ps
    g = pd.DataFrame({"ret": ret, "abs_ret": ret.abs(), "range_pips": rng, "tv": d1["tick_volume"]})
    wp = g.groupby(g.index.dayofweek.rename("dow")).agg(
        bars=("ret", "count"),
        mean_ret=("ret", "mean"),
        mean_abs_ret=("abs_ret", "mean"),
        mean_range_pips=("range_pips", "mean"),
        median_tick_vol=("tv", "median"),
    )
    wp = wp.reset_index()
    wp["weekday"] = [["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][int(d)] for d in wp["dow"]]
    wp["pair"] = pair
    return wp


def session_shares(hp: pd.DataFrame) -> dict:
    """Share of the daily range coming from each session (based on mean hourly range)."""
    s = hp.groupby("session")["mean_range_pips"].sum()
    tot = s.sum()
    return {k: round(100 * v / tot, 1) for k, v in s.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Focus universe: drop exotics that spread kills (confirmed in Phase 1)
    skip = {"USDNOK", "USDCNH", "USDMXN", "USDZAR"}
    pairs = sorted(p for p in SPECS.index if p not in skip)

    all_hp, all_wp, shares_rows, best_rows, rollover_rows = [], [], [], [], []

    for pair in pairs:
        try:
            hp = hourly_profile(pair)
            wp = weekday_profile(pair)
        except FileNotFoundError:
            continue
        hp.to_csv(OUT / f"hourly_profile_{pair}.csv", index=False)
        all_hp.append(hp); all_wp.append(wp)
        shares_rows.append({"pair": pair, **session_shares(hp)})

        # Best hours by |ret|/spread (highest = cheapest edge opportunity)
        hp2 = hp.copy()
        hp2["ret_per_spread"] = hp2["mean_range_pips"] / hp2["median_spread_m15"].replace(0, np.nan)
        top6 = hp2.nlargest(6, "ret_per_spread")[["hour", "session", "mean_range_pips",
                                                   "median_spread_m15", "ret_per_spread"]]
        top6.insert(0, "pair", pair); best_rows.append(top6)

        # Rollover check: 21-23 UTC vs 09-15 UTC
        hi_liq = hp[(hp.hour >= 9) & (hp.hour <= 15)]
        lo_liq = hp[(hp.hour >= 21) & (hp.hour <= 23)]
        rollover_rows.append({
            "pair": pair,
            "liquid_hrs_spread_med": round(hi_liq["median_spread_m15"].median(), 2),
            "rollover_hrs_spread_med": round(lo_liq["median_spread_m15"].median(), 2),
            "rollover_spread_mult": round(lo_liq["median_spread_m15"].median()
                                           / max(hi_liq["median_spread_m15"].median(), 1e-9), 2),
            "liquid_hrs_range_med": round(hi_liq["mean_range_pips"].median(), 2),
            "rollover_hrs_range_med": round(lo_liq["mean_range_pips"].median(), 2),
        })

    pd.concat(all_hp).to_csv(OUT / "hourly_profile_all.csv", index=False)
    pd.concat(all_wp).to_csv(OUT / "weekday_profile.csv", index=False)
    pd.DataFrame(shares_rows).to_csv(OUT / "session_shares.csv", index=False)
    pd.concat(best_rows).to_csv(OUT / "best_hours.csv", index=False)
    rc = pd.DataFrame(rollover_rows).sort_values("rollover_spread_mult", ascending=False)
    rc.to_csv(OUT / "rollover_check.csv", index=False)

    # ---- Report ----
    lines = ["PHASE 3  SESSION / HOUR / WEEKDAY PROFILE", "=" * 60, ""]
    ss = pd.DataFrame(shares_rows).set_index("pair")
    lines.append("Session share of mean hourly range (sums ~100%):")
    lines.append(ss.round(1).to_string())
    lines.append("")
    lines.append("Rollover window (21-23 UTC) vs liquid window (09-15 UTC):")
    lines.append(rc.to_string(index=False))
    lines.append("")
    # Average "best hour" across pairs
    top_pool = pd.concat(best_rows)
    best_hour_counts = top_pool.groupby("hour").size().sort_values(ascending=False)
    lines.append("Hours most often in the top-6 ret/spread list across pairs:")
    lines.append(best_hour_counts.to_string())
    lines.append("")
    # Weekday
    wp_all = pd.concat(all_wp)
    wd = wp_all.groupby("weekday")[["mean_ret", "mean_abs_ret", "mean_range_pips"]].mean()
    wd = wd.reindex(["Mon", "Tue", "Wed", "Thu", "Fri"])
    lines.append("Average weekday profile (across universe):")
    lines.append(wd.round(5).to_string())
    (OUT / "phase3_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
