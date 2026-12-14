"""Phase 1 - data audit and spread/cost table.

Reads data/<TF>/<PAIR>_<TF>.csv (from fetch_mt5_ohlcv.py) and writes to output/phase1_audit/:
    audit_summary.csv       per pair x timeframe: bars, date range, duplicates, bad OHLC, weekend bars,
                            gaps (> expected, excluding weekends), zero-range share, return outliers
    server_time_offset.csv  per pair: first-bar-of-week hour in winter vs summer (server time)
    spread_by_hour.csv      median / mean / p90 spread (points) per pair x server hour, from M15
    spread_summary.csv      per pair: median spread in pips, median daily range in pips, spread/ADR ratio
    audit_report.txt        human-readable findings and flags

Run:  python phase_1_data_audit.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUT = Path("output/phase1_audit")
TFS = {"M1": 1, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}  # minutes
JPY_LIKE = {"JPY", "HUF", "CZK"}  # 2/3-digit quote currencies (pip = 0.01)


def pip_size(pair: str) -> float:
    return 0.01 if pair[3:] in JPY_LIKE else 0.0001


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def audit_one(df: pd.DataFrame, tf_min: int) -> dict:
    n = len(df)
    dup = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated()].sort_index()
    bad_ohlc = int(((df.high < df[["open", "close", "low"]].max(axis=1)) |
                    (df.low > df[["open", "close", "high"]].min(axis=1)) |
                    (df[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())
    weekend = int((df.index.dayofweek >= 5).sum())  # Sat/Sun in server time (Sun bars may be legit)
    sat = int((df.index.dayofweek == 5).sum())
    # gaps: time between consecutive bars larger than expected, ignoring the normal weekend break
    dt = df.index.to_series().diff().dropna()
    exp = pd.Timedelta(minutes=tf_min)
    big = dt[dt > exp * 1.5]
    if tf_min < 1440:
        weekend_gap = big[big >= pd.Timedelta(hours=40)]
        gaps = big[big < pd.Timedelta(hours=40)]
    else:
        weekend_gap, gaps = big[big >= pd.Timedelta(days=4)], big[big < pd.Timedelta(days=4)]
    rng = df.high - df.low
    ret = np.log(df.close).diff().dropna()
    z = (ret - ret.mean()) / ret.std()
    return {
        "bars": n, "start": df.index[0], "end": df.index[-1], "duplicates": dup,
        "bad_ohlc": bad_ohlc, "saturday_bars": sat, "weekend_bars": weekend,
        "gaps_intraweek": len(gaps), "max_gap_hours": round(gaps.max().total_seconds() / 3600, 1) if len(gaps) else 0,
        "zero_range_pct": round(100 * float((rng == 0).mean()), 2),
        "ret_outliers_10sd": int((z.abs() > 10).sum()),
    }


def server_offset(h1: pd.DataFrame) -> dict:
    """First H1 bar of each trading week (server time). Winter vs summer hour shows the server's DST pattern."""
    wk = h1.index.to_series().groupby(h1.index.to_period("W-SAT")).min()
    hours = wk.dt.hour
    winter, summer = wk.dt.month.isin([12, 1, 2]), wk.dt.month.isin([6, 7, 8])
    mode = lambda s: int(s.mode().iloc[0]) if len(s) else -1
    return {"first_bar_hour_winter": mode(hours[winter]), "first_bar_hour_summer": mode(hours[summer]),
            "first_bar_weekday_mode": int(wk.dt.dayofweek.mode().iloc[0])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = sorted({p.name.split("_")[0] for p in (DATA / "D1").glob("*.csv")})
    rows, offs, spread_hr, spread_sum = [], [], [], []

    for pair in pairs:
        for tf, m in TFS.items():
            f = DATA / tf / f"{pair}_{tf}.csv"
            if f.exists():
                rows.append({"pair": pair, "tf": tf, **audit_one(load(f), m)})
        h1 = load(DATA / "H1" / f"{pair}_H1.csv")
        offs.append({"pair": pair, **server_offset(h1)})

        ps = pip_size(pair)
        m15 = load(DATA / "M15" / f"{pair}_M15.csv")
        pt = 10 * ps / 10 if False else ps / 10  # MT5 point = 1/10 pip on 5/3-digit quotes
        m15 = m15[m15.spread > 0]
        g = m15.groupby(m15.index.hour)["spread"]
        spread_hr.append(pd.DataFrame({"pair": pair, "hour": g.median().index,
                                       "median_pts": g.median().values, "mean_pts": g.mean().round(1).values,
                                       "p90_pts": g.quantile(0.9).values}))
        d1 = load(DATA / "D1" / f"{pair}_D1.csv").iloc[-250:]
        adr = ((d1.high - d1.low) / ps).median()
        med_sp = m15.spread.median() * pt / ps  # pips
        spread_sum.append({"pair": pair, "median_spread_pips": round(med_sp, 2),
                           "adr_pips_1y": round(adr, 1), "spread_pct_of_adr": round(100 * med_sp / adr, 2)})

    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / "audit_summary.csv", index=False)
    pd.DataFrame(offs).to_csv(OUT / "server_time_offset.csv", index=False)
    pd.concat(spread_hr).to_csv(OUT / "spread_by_hour.csv", index=False)
    ss = pd.DataFrame(spread_sum).sort_values("spread_pct_of_adr")
    ss.to_csv(OUT / "spread_summary.csv", index=False)

    off = pd.DataFrame(offs)
    lines = ["PHASE 1 DATA AUDIT", "=" * 60, ""]
    lines.append(f"Pairs: {len(pairs)}   datasets audited: {len(audit)}")
    for col, label in (("duplicates", "duplicate timestamps"), ("bad_ohlc", "bars with invalid OHLC"),
                       ("saturday_bars", "Saturday bars"), ("zero_range_pct", "max % zero-range bars"),
                       ("ret_outliers_10sd", "returns beyond 10 sd")):
        bad = audit[audit[col] > 0]
        lines.append(f"{label}: {int(bad[col].sum()) if col != 'zero_range_pct' else audit[col].max()} "
                     f"in {len(bad)} datasets")
    lines += ["", "Server time (first H1 bar of week, mode):",
              off.groupby(["first_bar_hour_winter", "first_bar_hour_summer"]).size().to_string(),
              "  (If the hour is the same in winter and summer, the server follows NY-close time, i.e. GMT+2/+3 "
              "with DST; Sunday 22:00 UTC open => ~Sun 00:00 server in winter... check against your broker.)",
              "", "Spread vs average daily range (cheapest first):", ss.to_string(index=False)]
    (OUT / "audit_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
