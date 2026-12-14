#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fetch_mt5_data.py
=================
Download OHLCV data from a MetaTrader 5 terminal and save it as CSV files.

Output layout (created inside the folder where this script lives, default "input"):

    input/
        EURUSD/
            EURUSD_1W.csv        EURUSD_1D.csv        EURUSD_4H.csv
            EURUSD_1H.csv        EURUSD_M15.csv
        GBPUSD/
            GBPUSD_1W.csv        GBPUSD_1D.csv        GBPUSD_4H.csv
            GBPUSD_1H.csv        GBPUSD_M15.csv
        ...
        _summary.csv             # one row per downloaded file
        README.md                # description of the data

Data coverage (as requested)
----------------------------
    Symbols    : EURUSD, GBPUSD, USDCAD, USDJPY, NZDUSD, GBPJPY,
                 EURJPY, USDCHF, NZDCAD, AUDUSD, AUDJPY
    1W  -> last 10 years        (weekly candles)
    1D  -> last 10 years        (daily candles)
    4H  -> last  6 years        (4-hour candles)
    1H  -> last  6 years        (hourly candles)
    M15 -> last  3 years        (15-minute candles)

Requirements
------------
    * Windows with MetaTrader 5 installed and logged into a broker account.
      (This script talks to the local MT5 terminal, so it only runs where MT5
      can run - it cannot fetch data on Linux/macOS and cannot fetch remotely.)
    * Python >= 3.8 with:
          pip install -r requirements.txt

Usage examples
--------------
    python fetch_mt5_data.py
    python fetch_mt5_data.py --symbols EURUSD GBPJPY
    python fetch_mt5_data.py --timeframes 1D 4H
    python fetch_mt5_data.py --out D:\\quant\\forexStrategyDesign\\input
    python fetch_mt5_data.py --path "C:\\Program Files\\MetaTrader 5\\terminal64.exe"
    python fetch_mt5_data.py --keep-incomplete
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

try:
    import MetaTrader5 as mt5
except Exception as exc:  # pragma: no cover - guard so we can print a friendly error
    mt5 = None
    MT5_IMPORT_ERROR = exc
else:
    MT5_IMPORT_ERROR = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = BASE_DIR / "input"

DEFAULT_SYMBOLS = [
    "EURUSD", "GBPUSD", "USDCAD", "USDJPY", "NZDUSD",
    "GBPJPY", "EURJPY", "USDCHF", "NZDCAD", "AUDUSD", "AUDJPY",
]

# timeframe label -> (MT5 constant name, years of history, expected bars per year)
TIMEFRAME_SPECS: Dict[str, Tuple[str, int, int]] = {
    "1W":  ("TIMEFRAME_W1", 10, 52),
    "1D":  ("TIMEFRAME_D1", 10, 261),
    "4H":  ("TIMEFRAME_H4", 6, 261 * 6),
    "1H":  ("TIMEFRAME_H1", 6, 261 * 24),
    "M15": ("TIMEFRAME_M15", 3, 261 * 96),
}

# Chunk duration (calendar days) used when a single copy_rates_range request
# is rejected by the terminal ("Invalid params" - happens on large ranges,
# e.g. ~3 years of M15 data). Each chunk stays small and safe.
CHUNK_DAYS = {"1W": 3652, "1D": 1826, "4H": 730, "1H": 365, "M15": 180}
MAX_RETRIES = 3
RETRY_SLEEP = 2.0

LOG = logging.getLogger("fetch_mt5")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch OHLCV data from MetaTrader 5.")
    p.add_argument("--symbols", nargs="+", default=None,
                   help="Subset of symbols (default: all 11).")
    p.add_argument("--timeframes", nargs="+", choices=list(TIMEFRAME_SPECS), default=None,
                   help="Subset of timeframes (default: all).")
    p.add_argument("--out", default=str(DEFAULT_OUT_DIR),
                   help="Output folder (default: ./input next to this script).")
    p.add_argument("--path", default=None,
                   help="Full path to terminal64.exe if MT5 is not found automatically.")
    p.add_argument("--login", type=int, default=None, help="Optional account login.")
    p.add_argument("--password", default=None, help="Optional account password.")
    p.add_argument("--server", default=None, help="Optional broker server name.")
    p.add_argument("--keep-incomplete", action="store_true",
                   help="Keep the last (still forming) bar. Default: drop it so every "
                        "bar in the CSV is a completed candle.")
    return p.parse_args(argv)


def resolve_symbol(requested: str) -> Optional[str]:
    """Return the exact MT5 symbol name for `requested` (handles broker suffixes).

    Brokers often rename symbols, e.g. EURUSD -> EURUSD.a, EURUSDm, EURUSDz,
    EURUSD.r ... We try the exact name first, then the shortest name that
    starts with it, then any name containing it.
    """
    if mt5 is None:
        return None
    if mt5.symbol_info(requested) is not None:
        return requested

    all_symbols = mt5.symbols_get()
    if all_symbols is None:
        return None
    names = [s.name for s in all_symbols]

    key = requested.lower()
    by_lower = {n.lower(): n for n in names}
    if key in by_lower:
        return by_lower[key]

    prefixes = [n for n in names if n.lower().startswith(key)]
    if prefixes:
        return min(prefixes, key=len)          # e.g. EURUSD.a over EURUSDplus

    contains = [n for n in names if key in n.lower()]
    if contains:
        return min(contains, key=len)
    return None


def _request_range(symbol: str, tf_const: str, from_dt: dt.datetime,
                   to_dt: dt.datetime, attempts: int = 1) -> Optional[object]:
    """Call copy_rates_range for one window, with a few retries."""
    rates = None
    for attempt in range(attempts):
        rates = mt5.copy_rates_range(symbol, tf_const, from_dt, to_dt)
        if rates is not None and len(rates) > 0:
            return rates
        if attempt + 1 < attempts:
            LOG.info("      retry %d/%d ...", attempt + 2, attempts)
            time.sleep(RETRY_SLEEP)
    return rates


def fetch_bars(symbol: str, tf_label: str, years: int,
               keep_incomplete: bool) -> Optional[pd.DataFrame]:
    """Fetch OHLCV bars for one symbol/timeframe via MT5 and clean them.

    Strategy: try one whole-range request first; if the terminal rejects it
    (MT5 error -2 'Invalid params' on oversized ranges), split the window into
    small calendar chunks, fetch each chunk, and concatenate the results.
    """
    tf_const = getattr(mt5, TIMEFRAME_SPECS[tf_label][0])

    now_utc = dt.datetime.now(dt.timezone.utc)
    date_from = (now_utc - dt.timedelta(days=int(round(years * 365.25)))).replace(tzinfo=None)
    date_to = now_utc.replace(tzinfo=None)

    # Fast path: whole range in one call.
    rates = _request_range(symbol, tf_const, date_from, date_to, attempts=1)
    if rates is not None and len(rates) > 0:
        frames = [pd.DataFrame(rates)]
    else:
        # Fallback: chunk the window.
        LOG.info("      whole-range request returned no data (%s); "
                 "fetching in %s-day chunks ...", mt5.last_error(),
                 CHUNK_DAYS[tf_label])
        frames = []
        cursor = date_from
        while cursor < date_to:
            chunk_end = min(cursor + dt.timedelta(days=CHUNK_DAYS[tf_label]), date_to)
            chunk = _request_range(symbol, tf_const, cursor, chunk_end,
                                   attempts=MAX_RETRIES)
            if chunk is not None and len(chunk) > 0:
                frames.append(pd.DataFrame(chunk))
            else:
                LOG.warning("      chunk %s .. %s returned no data (%s) - skipped",
                            cursor.date(), chunk_end.date(), mt5.last_error())
            cursor = chunk_end

    if not frames:
        last_err = mt5.last_error()
        raise RuntimeError("copy_rates_range returned no data (MT5 error={})".format(last_err))

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"time": "timestamp"})

    # Keep only bars inside the requested window (range may overshoot a little
    # because of timezone handling inside MT5).
    cutoff = int(date_from.timestamp())
    df = df[df["timestamp"] >= cutoff]

    # The very last bar is usually still forming -> drop it unless told otherwise.
    if not keep_incomplete and len(df) > 0:
        df = df.iloc[:-1]

    df = df.drop_duplicates(subset="timestamp", keep="last")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # MT5 stores the bar's opening instant as a unix timestamp -> convert to UTC.
    df.insert(0, "time",
              pd.to_datetime(df["timestamp"], unit="s", utc=True)
                .dt.strftime("%Y-%m-%d %H:%M:%S"))

    columns = ["time", "open", "high", "low", "close",
               "tick_volume", "spread", "real_volume"]
    return df[columns]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_fetch(args: argparse.Namespace, out_dir: Path, symbols: List[str],
              timeframes: List[str]) -> Tuple[List[dict], dict]:
    summary_rows: List[dict] = []
    mappings: dict = {}

    for sym in symbols:
        resolved = resolve_symbol(sym)
        if resolved is None:
            LOG.warning("[%s] NOT FOUND on this broker - skipped. If your broker "
                        "uses a suffix (EURUSD.a, EURUSDm, EURUSDz ...) this should "
                        "have been handled automatically; otherwise check with "
                        "--symbols.", sym)
            summary_rows.append(dict(symbol=sym, resolved_symbol="-", timeframe="-",
                                     file="-", rows=0, first="-", last="-",
                                     status="symbol_not_found"))
            continue

        if resolved != sym:
            LOG.info("[%s] -> broker symbol %r", sym, resolved)
        mappings[sym] = resolved

        sym_dir = out_dir / sym
        sym_dir.mkdir(parents=True, exist_ok=True)

        for tf_label in timeframes:
            _, years, bars_per_year = TIMEFRAME_SPECS[tf_label]
            try:
                df = fetch_bars(resolved, tf_label, years, args.keep_incomplete)
            except Exception as exc:
                LOG.warning("[%s/%s] fetch failed: %s", sym, tf_label, exc)
                summary_rows.append(dict(symbol=sym, resolved_symbol=resolved,
                                         timeframe=tf_label, file="-", rows=0,
                                         first="-", last="-", status="error"))
                continue

            if df is None or df.empty:
                LOG.warning("[%s/%s] no data returned (the broker may not keep "
                            "that much history).", sym, tf_label)
                summary_rows.append(dict(symbol=sym, resolved_symbol=resolved,
                                         timeframe=tf_label, file="-", rows=0,
                                         first="-", last="-", status="empty"))
                continue

            fname = "{}_{}.csv".format(sym, tf_label)
            df.to_csv(sym_dir / fname, index=False)

            expected_min = int(years * bars_per_year * 0.6)   # 60% = sanity floor
            status = "ok"
            if len(df) < expected_min:
                LOG.warning("[%s/%s] only %d bars (expected >= %d) - the broker "
                            "probably does not keep full history.", sym, tf_label,
                            len(df), expected_min)
                status = "short_history"

            LOG.info("[%s/%s] saved %s | %d rows | %s -> %s",
                     sym, tf_label, fname, len(df),
                     df["time"].iloc[0], df["time"].iloc[-1])

            summary_rows.append(dict(symbol=sym, resolved_symbol=resolved,
                                     timeframe=tf_label, file=fname, rows=len(df),
                                     first=df["time"].iloc[0], last=df["time"].iloc[-1],
                                     status=status))
    return summary_rows, mappings


def write_meta_files(out_dir: Path, summary_rows: List[dict],
                     mappings: dict, keep_incomplete: bool) -> None:
    """Write _summary.csv and README.md inside the output folder."""
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "_summary.csv", index=False)

    total_files = int((summary["status"] == "ok").sum()) + \
                  int((summary["status"] == "short_history").sum())
    total_rows = int(summary["rows"].sum())

    mapping_text = "\n".join(
        "    {}  ->  {}".format(k, v) for k, v in mappings.items()) or "    (none)"

    readme = """\
Forex OHLCV data - generated by fetch_mt5_data.py
=================================================
Generated on: {now}
Symbol/timeframe mapping used on this broker:
{mapping}

What is in here
---------------
One subfolder per symbol ({symbols}), each containing one CSV per timeframe:

    1W  : weekly candles,   last 10 years
    1D  : daily candles,    last 10 years
    4H  : 4-hour candles,   last  6 years
    1H  : hourly candles,   last  6 years
    M15 : 15-minute candles,last  3 years

CSV columns
-----------
    time        : bar opening time, UTC, format "YYYY-MM-DD HH:MM:SS"
    open        : first price of the bar
    high        : highest price of the bar
    low         : lowest price of the bar
    close       : last price of the bar
    tick_volume : number of tick (price) changes inside the bar
    spread      : average spread in points for the bar (may be 0 on some brokers)
    real_volume : real traded volume - almost always 0 for forex, ignore it

Notes
-----
* The last (still forming) bar of every timeframe was dropped
  (keep_incomplete = {keep}) so that every candle is completed.
* Times are UTC. Bars are stamped at their opening time, e.g. a daily bar
  stamped "2024-01-02 00:00:00" covers the 24h starting at that instant.
* History depth depends on your broker/server. If the oldest rows are much
  newer than the requested window, check _summary.csv - the status column
  flags files where the broker did not keep full history.
* Reload with pandas:  df = pd.read_csv("EURUSD/EURUSD_1D.csv", parse_dates=["time"])

Totals
------
    {total_files} files, {total_rows} rows of OHLCV data.
""".format(now=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           mapping=mapping_text,
           symbols=", ".join(DEFAULT_SYMBOLS),
           keep=("yes" if keep_incomplete else "no"),
           total_files=total_files,
           total_rows=total_rows)

    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if mt5 is None:
        LOG.error("MetaTrader5 python package is not installed / could not be imported.")
        LOG.error("  pip install -r requirements.txt   (or:  pip install MetaTrader5 pandas)")
        if MT5_IMPORT_ERROR is not None:
            LOG.error("Import error: %s", MT5_IMPORT_ERROR)
        return 1

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    symbols = args.symbols or DEFAULT_SYMBOLS
    timeframes = args.timeframes or list(TIMEFRAME_SPECS)
    LOG.info("Output folder : %s", out_dir)
    LOG.info("Symbols       : %s", ", ".join(symbols))
    LOG.info("Timeframes    : %s", ", ".join(timeframes))

    init_kwargs = {}
    if args.path:
        init_kwargs["path"] = args.path
    if args.login is not None:
        init_kwargs["login"] = args.login
    if args.password:
        init_kwargs["password"] = args.password
    if args.server:
        init_kwargs["server"] = args.server

    LOG.info("Initialising MetaTrader 5 terminal ...")
    if not mt5.initialize(**init_kwargs):
        LOG.error("MT5 initialisation failed: %s", mt5.last_error())
        LOG.error("Make sure the MetaTrader 5 terminal is installed, starts, and "
                  "you are logged into a broker account (File > Login).")
        return 1

    try:
        acc = mt5.account_info()
        if acc is not None:
            LOG.info("Connected. Account %s @ %s | %s | balance %.2f",
                     acc.login, acc.server, acc.currency, acc.balance)
        else:
            LOG.info("Connected to the terminal (no active trade account shown).")

        summary_rows, mappings = run_fetch(args, out_dir, symbols, timeframes)
        write_meta_files(out_dir, summary_rows, mappings, args.keep_incomplete)

        LOG.info("")
        LOG.info("Summary (also saved as %s):", out_dir / "_summary.csv")
        if summary_rows:
            print(pd.DataFrame(summary_rows).to_string(index=False))
        else:
            LOG.warning("Nothing was downloaded.")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    sys.exit(main())
