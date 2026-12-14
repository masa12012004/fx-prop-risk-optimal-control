"""Fetch tick + M1/M15/H1/H4/D1 data for the prop-firm pair universe from local MetaTrader 5.

Lookback per dataset (override with --years-*):
    D1, H4 : 10y    H1 : 5y    M15 : 3y    M1 : 1y    ticks : 1 month

Usage:
    python fetch_mt5_ohlcv.py
    python fetch_mt5_ohlcv.py --symbols EURUSD GBPUSD --no-ticks
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

PAIRS = [
    "NZDCHF", "GBPCHF", "USDZAR", "USDCNH",
    "GBPCAD", "AUDNZD", "NZDJPY", "USDNOK", "AUDCHF", "USDMXN",
    "GBPNZD", "EURNZD", "CADCHF", "NZDCAD",
    "EURCHF", "AUDJPY", "NZDUSD", "CHFJPY", "EURAUD", "CADJPY",
    "GBPAUD", "EURCAD", "AUDCAD",
    "EURUSD", "GBPUSD", "EURJPY", "USDJPY", "AUDUSD", "USDCHF",
    "GBPJPY", "USDCAD", "EURGBP",
]

TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1, "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1,
}
YEARS = {"M1": 1, "M15": 3, "H1": 5, "H4": 10, "D1": 10}
# days per request so no call exceeds the terminal's bar limit
CHUNK_DAYS = {"M1": 30, "M15": 365, "H1": 730, "H4": 1825, "D1": 3650}
OHLC_COLS = ["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]


def resolve_symbol(base: str, available: set) -> str | None:
    """Match EURUSD to the broker's name (EURUSD, EURUSDm, EURUSD.a, ...)."""
    if base in available:
        return base
    cands = sorted((n for n in available if n.upper().startswith(base)), key=len)
    return cands[0] if cands else None


def fetch_rates(symbol, tf_name, start, end) -> pd.DataFrame:
    step, frames, cur = timedelta(days=CHUNK_DAYS[tf_name]), [], start
    while cur < end:
        nxt = min(cur + step, end)
        rates = mt5.copy_rates_range(symbol, TIMEFRAMES[tf_name], cur, nxt)
        if rates is not None and len(rates):
            frames.append(pd.DataFrame(rates))
        cur = nxt
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], unit="s")  # broker server time
    return df.drop_duplicates("time").sort_values("time").set_index("time")[OHLC_COLS]


def fetch_ticks(symbol, start, end) -> pd.DataFrame:
    frames, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=1), end)
        t = mt5.copy_ticks_range(symbol, cur, nxt, mt5.COPY_TICKS_ALL)
        if t is not None and len(t):
            frames.append(pd.DataFrame(t))
        cur = nxt
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time_msc"], unit="ms")
    return df.drop_duplicates("time_msc").set_index("time")[["bid", "ask", "last", "volume", "flags"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=PAIRS)
    ap.add_argument("--out", default="data")
    ap.add_argument("--tick-days", type=int, default=30)
    ap.add_argument("--no-ticks", action="store_true")
    ap.add_argument("--path", default=None, help="terminal64.exe path if auto-detect fails")
    args = ap.parse_args()

    if not (mt5.initialize(path=args.path) if args.path else mt5.initialize()):
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")
    info = mt5.terminal_info()
    print(f"Connected: {info.name} | max bars in chart: {info.maxbars}", flush=True)

    available = {s.name for s in mt5.symbols_get()}
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    out = Path(args.out)

    for base in args.symbols:
        sym = resolve_symbol(base.upper(), available)
        if sym is None:
            print(f"[skip] {base}: not offered by this broker", flush=True)
            continue
        mt5.symbol_select(sym, True)
        for tf in TIMEFRAMES:
            start = end - timedelta(days=int(365.25 * YEARS[tf]))
            df = fetch_rates(sym, tf, start, end)
            if df.empty:
                print(f"[warn] {sym} {tf}: no data", flush=True)
                continue
            (out / tf).mkdir(parents=True, exist_ok=True)
            df.to_csv(out / tf / f"{base}_{tf}.csv")
            print(f"[ok] {sym} {tf}: {len(df):,} bars {df.index[0]} -> {df.index[-1]}", flush=True)
        if not args.no_ticks:
            df = fetch_ticks(sym, end - timedelta(days=args.tick_days), end)
            if df.empty:
                print(f"[warn] {sym} ticks: no data", flush=True)
            else:
                (out / "ticks").mkdir(parents=True, exist_ok=True)
                df.to_csv(out / "ticks" / f"{base}_ticks.csv.gz")
                print(f"[ok] {sym} ticks: {len(df):,}", flush=True)

    mt5.shutdown()


if __name__ == "__main__":
    main()
