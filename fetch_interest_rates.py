"""Fetch interest rates for all 12 currencies in the 32-pair universe (for carry / rate-differential research).

Source: FRED keyless CSV endpoint (no API key).
Writes to data/rates/:
    <CCY>_3M.csv          3-month interbank rate, monthly (OECD series)
    <CCY>_ON.csv          overnight / call-money rate, monthly (OECD series)
    policy_daily.csv      daily USD Fed Funds, ECB deposit rate (where available)
    rates_3M_wide.csv     all currencies side by side, monthly
    rates_ON_wide.csv
    pair_carry_daily.csv  daily, forward-filled, base-minus-quote differential for each pair
                          (3M and ON), shifted by one month publication lag to avoid look-ahead

Run:  python fetch_interest_rates.py
"""
import io
from pathlib import Path

import pandas as pd
import requests

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"

# CNH is offshore yuan; CNY onshore rate is the closest available proxy.
CCYS = ["USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "NOK", "ZAR", "MXN", "CNY"]
CODE = {"EUR": "EZ", "CNY": "CN"}  # OECD country codes differ from currency for these

PAIRS = [
    "NZDCHF", "GBPCHF", "USDZAR", "USDCNH", "GBPCAD", "AUDNZD", "NZDJPY", "USDNOK",
    "AUDCHF", "USDMXN", "GBPNZD", "EURNZD", "CADCHF", "NZDCAD", "EURCHF", "AUDJPY",
    "NZDUSD", "CHFJPY", "EURAUD", "CADJPY", "GBPAUD", "EURCAD", "AUDCAD", "EURUSD",
    "GBPUSD", "EURJPY", "USDJPY", "AUDUSD", "USDCHF", "GBPJPY", "USDCAD", "EURGBP",
]

# daily policy-type series that exist back far enough to be useful
DAILY = {"USD_FF": "DFF", "EUR_DFR": "ECBDFR", "GBP_SONIA": "IUDSOIA"}


def fred(sid: str) -> pd.Series | None:
    try:
        r = requests.get(FRED.format(sid=sid), timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True)
        s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
        return s if len(s) else None
    except Exception as e:
        print(f"[fail] {sid}: {e}")
        return None


def monthly(prefix: str, ccy: str) -> pd.Series | None:
    cc = CODE.get(ccy, ccy[:2])
    return fred(f"{prefix}{cc}M156N")


def main():
    out = Path("data/rates")
    out.mkdir(parents=True, exist_ok=True)
    wide = {"3M": {}, "ON": {}}

    for tag, prefix in (("3M", "IR3TIB01"), ("ON", "IRSTCI01")):
        for ccy in CCYS:
            s = monthly(prefix, ccy)
            if s is None:
                print(f"[warn] {ccy} {tag}: unavailable")
                continue
            s.rename(ccy).to_csv(out / f"{ccy}_{tag}.csv")
            wide[tag][ccy] = s
            print(f"[ok] {ccy} {tag}: {len(s)} obs {s.index[0].date()} -> {s.index[-1].date()}")
        pd.DataFrame(wide[tag]).to_csv(out / f"rates_{tag}_wide.csv")

    daily = {k: fred(v) for k, v in DAILY.items()}
    daily = pd.DataFrame({k: v for k, v in daily.items() if v is not None})
    daily.to_csv(out / "policy_daily.csv")

    # Daily pair carry. Monthly obs are dated the 1st of the month but only known after month end,
    # so shift one month before forward-filling to the daily calendar.
    days = pd.date_range("2000-01-01", pd.Timestamp.today().normalize(), freq="D")
    cols = {}
    for tag, w in wide.items():
        w = pd.DataFrame(w)
        w.index = w.index + pd.offsets.MonthBegin(1)
        d = w.reindex(days.union(w.index)).ffill().reindex(days)
        for p in PAIRS:
            base, quote = p[:3], p[3:]
            base = "CNY" if base == "CNH" else base
            quote = "CNY" if quote == "CNH" else quote
            if base in d and quote in d:
                cols[f"{p}_{tag}"] = d[base] - d[quote]
    pd.DataFrame(cols).dropna(how="all").to_csv(out / "pair_carry_daily.csv", index_label="date")
    print(f"[ok] pair_carry_daily.csv: {len(cols)} columns")

    # "Best" daily rate per currency, full history: true daily series where they exist (current to today),
    # otherwise the lagged monthly 3M. Daily series are known same-day so no lag is applied.
    w3 = pd.DataFrame(wide["3M"])
    w3.index = w3.index + pd.offsets.MonthBegin(1)
    best = w3.reindex(days.union(w3.index)).ffill().reindex(days)
    for ccy, col in (("USD", "USD_FF"), ("EUR", "EUR_DFR"), ("GBP", "GBP_SONIA")):
        if col in daily:
            d = daily[col].reindex(days.union(daily.index)).ffill().reindex(days)
            best[ccy] = d.combine_first(best[ccy])  # daily series first, monthly 3M before it starts
    best.dropna(how="all").to_csv(out / "rate_best_daily.csv", index_label="date")
    pc = {}
    for p in PAIRS:
        b, q = ("CNY" if c == "CNH" else c for c in (p[:3], p[3:]))
        if b in best and q in best:
            pc[p] = best[b] - best[q]
    pd.DataFrame(pc).dropna(how="all").to_csv(out / "pair_carry_best_daily.csv", index_label="date")
    print(f"[ok] rate_best_daily.csv, pair_carry_best_daily.csv ({len(pc)} pairs)")


if __name__ == "__main__":
    main()
