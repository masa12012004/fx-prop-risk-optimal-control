"""
fetch_rates_data.py
===================
Download short-term interest rates for the 8 currencies that appear in the
11 forex pairs under input/.  Needed for carry-trade style strategies
(SSRN-3247865 sections 8.2 - 8.4).

Source: FRED (Federal Reserve Bank of St. Louis), keyless CSV endpoint.
No API key required.

Two product sets are written to input/rates/:

  1. 3-month interbank rates (monthly, OECD-standardized series,
     1990-present for most currencies).  File: <CCY>_3M.csv
     These are the typical "carry" proxies in the literature.

  2. Daily overnight / policy rates where available (USD, EUR, GBP).
     File: <CCY>_ON.csv
     Useful for daily carry PnL accrual.

A merged wide-format file rates_3M_wide.csv is also written so you can
compute interest-rate differentials directly:
    carry(EURUSD) = EUR_3M - USD_3M, etc.

Run:
    python fetch_rates_data.py
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"

# OECD 3-month interbank rate, monthly, percent per annum.
# Covers all 8 currencies in the input/ pairs.
MONTHLY_3M = {
    "USD": "IR3TIB01USM156N",
    "EUR": "IR3TIB01EZM156N",
    "GBP": "IR3TIB01GBM156N",
    "JPY": "IR3TIB01JPM156N",
    "CHF": "IR3TIB01CHM156N",
    "CAD": "IR3TIB01CAM156N",
    "AUD": "IR3TIB01AUM156N",
    "NZD": "IR3TIB01NZM156N",
}

# Daily overnight / policy-adjacent rates (available for a subset).
DAILY_ON = {
    "USD": "SOFR",       # Secured Overnight Financing Rate (from 2018)
    "USD_FF": "DFF",     # Effective Fed Funds (back to 1954)
    "EUR": "ECBESTRVOLWGTTRMDMNRT",  # ESTR (from 2019)
    "EUR_DFR": "ECBDFR", # ECB Deposit Facility Rate (back to 1999)
    "GBP": "IUDSOIA",    # SONIA daily
}

OUT_DIR = Path(__file__).resolve().parent / "input" / "rates"


def fetch_series(series_id: str, retries: int = 3, pause: float = 2.0) -> pd.DataFrame:
    url = FRED_CSV.format(sid=series_id)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            # FRED returns columns: observation_date, <SERIES_ID>
            df.columns = [c.strip() for c in df.columns]
            date_col = df.columns[0]
            val_col = df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col])
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.rename(columns={date_col: "date", val_col: "rate_pct"})
            return df.dropna(subset=["rate_pct"]).reset_index(drop=True)
        except Exception as exc:
            last_err = exc
            print(f"  attempt {attempt}/{retries} failed for {series_id}: {exc}")
            if attempt < retries:
                time.sleep(pause)
    raise RuntimeError(f"Failed to fetch {series_id}: {last_err}")


def download_group(group_name: str, mapping: dict[str, str], suffix: str) -> dict[str, pd.DataFrame]:
    print(f"\n=== {group_name} ===")
    out: dict[str, pd.DataFrame] = {}
    for label, sid in mapping.items():
        print(f"  {label:8s}  <- FRED:{sid}")
        try:
            df = fetch_series(sid)
        except RuntimeError as exc:
            print(f"    SKIP: {exc}")
            continue
        path = OUT_DIR / f"{label}_{suffix}.csv"
        df.to_csv(path, index=False)
        print(f"    {len(df):6d} rows, {df['date'].min().date()} .. {df['date'].max().date()}  -> {path.name}")
        out[label] = df
    return out


def build_wide(monthly: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for ccy, df in monthly.items():
        frames.append(df.rename(columns={"rate_pct": ccy}).set_index("date")[[ccy]])
    wide = pd.concat(frames, axis=1).sort_index()
    wide.index.name = "date"
    return wide


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing to: {OUT_DIR}")

    monthly = download_group("Monthly 3M interbank rates", MONTHLY_3M, "3M")
    _ = download_group("Daily overnight rates (subset)", DAILY_ON, "ON")

    if monthly:
        wide = build_wide(monthly)
        wide_path = OUT_DIR / "rates_3M_wide.csv"
        wide.to_csv(wide_path)
        print(f"\nWide-format merged file: {wide_path.name}")
        print(f"  columns: {list(wide.columns)}")
        print(f"  rows:    {len(wide)}  ({wide.index.min().date()} .. {wide.index.max().date()})")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
